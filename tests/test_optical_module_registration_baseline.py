import csv
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from registration import optical_module_registration_baseline as registration


SOURCE = np.array([[12., 40.], [100., 30.], [98., 48.]])
LINE = np.array([[34., 34.5], [91., 35.]])


def transform(points, scale=1., degrees=0., shift=(0., 0.)):
    angle = np.radians(degrees)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return scale * (np.asarray(points) @ rotation.T) + shift


def shape(label, points, group=None):
    return dict(label=label, points=np.asarray(points).tolist(), group_id=group,
                shape_type='line' if label in ('left_line', 'c_line') else 'rectangle')


def annotation(name='image.jpg', group=None):
    # Hole 1 is a rotated four-vertex rectangle; hole 2 uses standard LabelMe diagonal corners.
    hole1 = transform([[-4,-2], [4,-2], [4,2], [-4,2]], degrees=23, shift=SOURCE[1])
    return dict(imagePath=name, imageWidth=160, imageHeight=96, shapes=[
        shape('gmk', [[5,10], [140,75]], group),
        shape('left_line', [[12,35], [12,45]], group),
        shape('hole1', hole1, group), shape('hole2', [[94,45], [102,51]], group),
        shape('c_line', LINE, group),
    ])


class SimilarityTests(unittest.TestCase):
    def verify_fit(self, scale=1., degrees=0., shift=(0., 0.)):
        target = transform(SOURCE, scale, degrees, shift)
        expected = transform(LINE, scale, degrees, shift)
        for fit in (registration.fit_similarity(SOURCE, target), registration.fit_two_point(SOURCE, target)):
            self.assertAlmostEqual(fit.scale, scale, places=10)
            self.assertAlmostEqual(fit.rotation_deg, degrees, places=10)
            np.testing.assert_allclose([fit.tx, fit.ty], shift, atol=1e-9)
            np.testing.assert_allclose(fit.transform(LINE), expected, atol=1e-9)
            np.testing.assert_allclose(fit.errors, 0, atol=1e-9)
            self.assertGreater(fit.condition, 1)

    def test_identity(self):
        self.verify_fit()

    def test_translation(self):
        self.verify_fit(shift=(53, -17))

    def test_rotation(self):
        self.verify_fit(degrees=32)

    def test_scale(self):
        self.verify_fit(scale=1.67)

    def test_composed_transform(self):
        self.verify_fit(scale=.72, degrees=-23, shift=(109, 61))

    def test_reflection_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Mirrored'):
            registration.fit_similarity(SOURCE, SOURCE * [-1, 1] + [200, 0])

    def test_reversed_endpoints(self):
        result = registration.line_errors(LINE, LINE[::-1])
        self.assertTrue(result['gt_endpoints_swapped'])
        for key in registration.METRICS:
            self.assertAlmostEqual(result[key], 0, places=10)

    def test_ground_truth_does_not_affect_prediction(self):
        target = transform(SOURCE, .83, -7, (42, 15))
        original = registration.evaluate(SOURCE, LINE, target, LINE)
        shifted = registration.evaluate(SOURCE, LINE, target, LINE + [82, 37])
        np.testing.assert_array_equal(original[1], shifted[1])
        np.testing.assert_array_equal(original[2], shifted[2])
        self.assertNotEqual(original[0]['mid_error_px'], shifted[0]['mid_error_px'])

    def test_axis_wise_perturbations(self):
        fit = registration.fit_similarity(SOURCE, SOURCE)
        two = registration.fit_two_point(SOURCE, SOURCE)
        rows = list(registration.perturbations('image.jpg', 'm1', SOURCE, SOURCE, LINE, fit, two))
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({(row['anchor'], row['axis'], row['delta_px']) for row in rows}), 12)
        self.assertTrue(all(row['status'] == 'ok' and row['mid_shift_px'] > 0 for row in rows))


class AnnotationTests(unittest.TestCase):
    def test_parse_labelme_anchors(self):
        doc = registration.parse_annotation(json.loads(json.dumps(annotation())), (160, 96))
        instances, unassigned = registration.associate_instances(doc)
        self.assertEqual(len(instances), 1)
        self.assertFalse(unassigned)
        features, reason, _ = registration.check_instance(instances[0], doc)
        self.assertEqual(reason, '')
        np.testing.assert_allclose(registration.extract_anchors(features), SOURCE, atol=1e-4)
        np.testing.assert_array_equal(features['c_line'].points, LINE)

    def test_coordinate_scaling_separately_for_x_and_y(self):
        doc = registration.parse_annotation(annotation(), (80, 72))
        self.assertEqual(doc.scale_xy, (.5, .75))
        instances, _ = registration.associate_instances(doc)
        features, _, _ = registration.check_instance(instances[0], doc)
        np.testing.assert_allclose(registration.extract_anchors(features), SOURCE * [.5, .75], atol=1e-4)
        np.testing.assert_allclose(features['c_line'].points, LINE * [.5, .75])

    def test_missing_annotations_are_skipped(self):
        for omitted in ('hole2', 'c_line'):
            with self.subTest(omitted=omitted):
                doc = annotation()
                doc['shapes'] = [item for item in doc['shapes'] if item['label'] != omitted]
                parsed = registration.parse_annotation(doc, (160, 96))
                instances, _ = registration.associate_instances(parsed)
                features, reason, detail = registration.check_instance(instances[0], parsed)
                self.assertIsNone(features)
                self.assertEqual(reason, 'missing_labels')
                self.assertEqual(detail, omitted)

    def test_group_id_priority_and_ambiguous_ungrouped_boxes(self):
        for group in (None, 7):
            with self.subTest(group=group):
                doc = annotation(group=group)
                doc['shapes'].append(shape('gmk', [[4,9], [141,76]]))
                parsed = registration.parse_annotation(doc, (160, 96))
                instances, _ = registration.associate_instances(parsed)
                first, reason, _ = registration.check_instance(instances[0], parsed)
                if group is None:
                    self.assertIsNone(first)
                    self.assertEqual(reason, 'ambiguous_association')
                else:
                    self.assertIsNotNone(first)
                    self.assertEqual(instances[0].association, 'group_id')

    def test_boundary_truncation(self):
        doc = annotation()
        doc['shapes'][0]['points'][0][0] = 0
        parsed = registration.parse_annotation(doc, (160, 96))
        instances, _ = registration.associate_instances(parsed)
        self.assertEqual(registration.check_instance(instances[0], parsed)[1], 'incomplete_visibility')


class ExperimentTests(unittest.TestCase):
    def test_writes_outputs_and_isolates_bad_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root/'inputs'; data.mkdir()
            output = root/'outputs'

            def write_pair(directory, name):
                img = directory/f'{name}.jpg'
                label = img.with_suffix('.json')
                self.assertTrue(cv2.imwrite(str(img), np.full((96,160,3), 150, dtype=np.uint8)))
                label.write_text(json.dumps(annotation(img.name)), encoding='utf-8')
                return img, label

            template_img, template_doc = write_pair(root, 'template')
            write_pair(data, 'good')
            write_pair(data, Path(registration.DEFAULT_EXCLUDE).stem)
            _, bad_label = write_pair(data, 'bad')
            bad_label.write_text('{bad json', encoding='utf-8')
            summary = registration.run_experiment(template_img, template_doc, data, output)
            self.assertEqual(summary['counts']['instances_ok'], 1)
            self.assertEqual(summary['counts']['excluded_images'], 1)
            self.assertEqual(summary['counts']['invalid_entries'], 1)
            self.assertEqual(summary['metrics']['three_anchor']['mid_error_px']['n'], 1)
            self.assertAlmostEqual(summary['metrics']['two_point']['mid_error_px']['max'], 0)
            self.assertEqual(len(list((output/'overlays').glob('*.jpg'))), 1)
            self.assertTrue((output/'worst_samples.jpg').is_file())
            with (output/'per_sample_perturbations.csv').open(encoding='utf-8-sig') as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 12)


if __name__ == '__main__':
    unittest.main()
