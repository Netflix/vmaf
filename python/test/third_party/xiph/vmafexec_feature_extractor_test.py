import os
import tempfile
import unittest

import numpy as np

from test.testutil import set_default_576_324_videos_for_testing
from vmaf.core.asset import Asset
from vmaf.third_party.xiph.vmafexec_feature_extractor import PsnrhvsFeatureExtractor
from vmaf.tools.misc import MyTestCase


class FeatureExtractorTest(MyTestCase):

    def setUp(self):
        super().setUp()

    def tearDown(self):
        if hasattr(self, 'fextractor'):
            self.fextractor.remove_results()
        super().tearDown()

    def test_run_psnrhvs_fextractor(self):
        ref_path, dis_path, asset, asset_original = set_default_576_324_videos_for_testing()
        self.fextractor = PsnrhvsFeatureExtractor(
            [asset, asset_original],
            None, fifo_mode=False,
            result_store=None
        )
        self.fextractor.run(parallelize=True)
        results = self.fextractor.results
        self.assertAlmostEqual(results[0]['PSNRHVS_feature_psnr_hvs_score'], 31.33038969, places=4)
        self.assertAlmostEqual(results[0]['PSNRHVS_feature_psnr_hvs_y_score'], 30.57870829, places=4)
        self.assertAlmostEqual(results[0]['PSNRHVS_feature_psnr_hvs_cb_score'], 37.25848554, places=4)
        self.assertAlmostEqual(results[0]['PSNRHVS_feature_psnr_hvs_cr_score'], 38.20024250, places=4)
        self.assertAlmostEqual(results[1]['PSNRHVS_feature_psnr_hvs_score'], float('inf'), places=4)
        self.assertAlmostEqual(results[1]['PSNRHVS_feature_psnr_hvs_y_score'], float('inf'), places=4)
        self.assertAlmostEqual(results[1]['PSNRHVS_feature_psnr_hvs_cb_score'], float('inf'), places=4)
        self.assertAlmostEqual(results[1]['PSNRHVS_feature_psnr_hvs_cr_score'], float('inf'), places=4)

    def test_psnrhvs_block_order(self):
        # 512 = 8 + 72 * 7, so reversing the rows preserves the block grid.
        width = height = 512
        ref = np.full((2, height * 3 // 2, width), 128, dtype=np.uint8)
        dis = ref.copy()
        dis[0, :height] = 129
        # Leave the shared boundary rows unchanged so each 8x8 block is
        # symmetric. Reversing the rows now only changes the order of the errors.
        dis[0, 1:7] = 255
        dis[1, :height] = dis[0, :height][::-1]

        with tempfile.TemporaryDirectory() as tmpdir:
            ref_path = os.path.join(tmpdir, 'ref.yuv')
            dis_path = os.path.join(tmpdir, 'dis.yuv')
            ref.tofile(ref_path)
            dis.tofile(dis_path)
            asset = Asset(dataset='test', content_id=0, asset_id=0,
                          ref_path=ref_path, dis_path=dis_path,
                          asset_dict={'width': width, 'height': height})
            self.fextractor = PsnrhvsFeatureExtractor([asset], None, fifo_mode=False)
            self.fextractor.run()
            first, last = self.fextractor.results[0]['PSNRHVS_feature_psnr_hvs_y_scores']
            self.assertTrue(np.isfinite(first))
            self.assertAlmostEqual(first, last, places=6)
