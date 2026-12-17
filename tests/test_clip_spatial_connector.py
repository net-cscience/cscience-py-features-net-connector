import unittest
from pathlib import Path

from cscience.features.api.utils.measure_time import measure_time

from cscience.features.net_connector.clip_spatial_connector.clip_spatial_connector import get_service_info, \
    get_feature_info, \
    initialize_once, image_regions, score_regions

FIXTURE_ROOT = Path(__file__).parent / "fixtures"


class ClipSpatialConnectorTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.image_bytes = (FIXTURE_ROOT / "flickr-dog-1.jpg").read_bytes()
        initialize_once(str(FIXTURE_ROOT / "config"), False)

    @classmethod
    def tearDownClass(cls):
        # runs once after all tests in this class
        pass

    def setUp(self):
        # runs before each test method
        pass

    def tearDown(self):
        # runs after each test method
        pass


    def test_service_info(self):
        info = get_service_info()
        self.assertTrue(isinstance(info, str))


    def test_feature_info(self):
        info = get_feature_info()
        self.assertTrue(isinstance(info, str))


    @measure_time(times=10, ignore_first=True)
    def test_image_regions(self):
        regions = image_regions(self.image_bytes)
        self.assertTrue(regions.vectors)

    @measure_time(times=10, ignore_first=True)
    def test_score_regions(self):
        regions = image_regions(self.image_bytes)
        queries = ["a photo of a dog", "a photo of a cat"]
        scores = score_regions(queries, regions)
        self.assertEqual(scores.query_count, len(queries))


if __name__ == '__main__':
    unittest.main()
