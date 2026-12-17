import unittest
from pathlib import Path

from cscience.features.api.utils.measure_time import measure_time

from cscience.features.net_connector.clip_connector.clip_connector import get_service_info, get_feature_info, \
    initialize_once, embed_text, embed_image
from cscience.features.net_connector.clip_connector import clip_siglip_connector as siglip

FIXTURE_ROOT = Path(__file__).parent / "fixtures"


class ClipConnectorTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.image_bytes = (FIXTURE_ROOT / "flickr-dog-1.jpg").read_bytes()
        initialize_once()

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

    def test_clip_and_siglip_use_separate_models(self):
        """Initializing SigLIP keeps the default CLIP model available."""
        query = "a photo of a dog"

        self.assertEqual(len(embed_text(query)), 512)

        siglip.initialize_once(overrides={
            "model_name": "ViT-gopt-16-SigLIP2-384",
            "pretrained": "webli",
        })

        self.assertEqual(len(siglip.embed_text(query)), 1536)
        self.assertEqual(len(embed_text(query)), 512)

    def test_feature_info(self):
        info = get_feature_info()
        self.assertTrue(isinstance(info, str))


    @measure_time(times=10, ignore_first=True)
    def test_text(self):
        embed_text("a photo of a cat")

    @measure_time(times=10, ignore_first=True)
    def test_image(self):
        self.assertEqual(len(embed_image(self.image_bytes)), 512)


if __name__ == '__main__':
    unittest.main()
