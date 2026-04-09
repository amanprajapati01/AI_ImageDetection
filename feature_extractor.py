"""
feature_extractor.py
90-feature extractor for AI vs Real image detection.
Used by both the Colab training notebook and the Flask API.
"""

import cv2
import numpy as np
from scipy.fftpack import dct
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
import warnings
warnings.filterwarnings('ignore')


FEATURE_NAMES = [
    # DCT (10)
    'dct_mean','dct_std','dct_abs_mean','dct_max','dct_min',
    'dct_low_freq','dct_high_freq','dct_low_std','dct_high_std','dct_energy',
    # Noise (8)
    'laplacian_var','noise_std','noise_mean','noise_max','noise_p95',
    'sobel_x_var','sobel_y_var','edge_density',
    # Texture (12)
    'lbp_0','lbp_1','lbp_2','lbp_3','lbp_4',
    'glcm_contrast','glcm_dissim','glcm_homogen','glcm_energy','glcm_corr',
    'texture_std','texture_mean',
    # Color (10)
    'r_mean','g_mean','b_mean','r_std','g_std','b_std',
    'rg_corr','rb_corr','gb_corr','saturation',
    # Face/Spatial (5)
    'symmetry','smoothness','local_var','center_std','brightness',
    # FFT (8)
    'fft_low_energy','fft_mid_energy','fft_high_energy',
    'fft_low_ratio','fft_high_ratio','fft_std','fft_range','fft_peaks',
    # Benford (3)
    'benford_deviation','benford_chi','benford_max_dev',
    # ELA (5)
    'ela_mean','ela_std','ela_max','ela_p95','ela_ratio',
    # GAN artifacts (10)
    'checker_h','checker_v','noise_uniformity','edge_consistency',
    'rg_independence','rb_independence','hf_power',
    'noise_q1','noise_q2','noise_q3',
    # Color coherence (6)
    'hue_entropy','sat_mean','sat_std','oversaturated','v_skew','unique_ratio',
    # Edge quality (4)
    'edge_ratio','direction_entropy','grad_mean','grad_std',
    # Statistical (9)
    'pixel_skew','pixel_kurt','block_h','block_v',
    'rich_regions','pixel_entropy','glcm_entropy','local_std_mean','local_std_std'
]


class FeatureExtractor:
    """Extracts 90 forensic features from an image for AI detection."""

    # ── ORIGINAL FEATURES (45) ──────────────────────────────────────────

    def extract_dct_features(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
        d = dct(dct(gray.T, norm='ortho').T, norm='ortho')
        h, w = d.shape
        r = max(1, min(50, h//4, w//4))
        return [
            np.mean(d), np.std(d), np.mean(np.abs(d)),
            float(np.max(d)), float(np.min(d)),
            float(np.mean(d[:r, :r])),
            float(np.mean(d[-r:, -r:])),
            float(np.std(d[:r, :r])),
            float(np.std(d[-r:, -r:])),
            float(np.sum(np.abs(d) > 100))
        ]

    def extract_noise_features(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        blur  = cv2.GaussianBlur(gray, (5, 5), 0)
        noise = gray.astype(float) - blur.astype(float)
        return [
            lap_var, float(np.std(noise)), float(np.mean(np.abs(noise))),
            float(np.max(noise)), float(np.percentile(np.abs(noise), 95)),
            float(cv2.Sobel(gray, cv2.CV_64F, 1, 0).var()),
            float(cv2.Sobel(gray, cv2.CV_64F, 0, 1).var()),
            float(cv2.Canny(gray, 100, 200).sum()) / gray.size
        ]

    def extract_texture_features(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lbp = local_binary_pattern(gray, 8, 1, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
        lbp_hist = lbp_hist / (lbp_hist.sum() + 1e-10)
        gray_uint8 = (gray.astype(np.float32) / gray.max() * 255).astype(np.uint8) if gray.max() > 0 else gray.astype(np.uint8)
        glcm = graycomatrix(gray_uint8, [1], [0, np.pi/4, np.pi/2], levels=256, symmetric=True, normed=True)
        return list(lbp_hist[:5]) + [
            float(graycoprops(glcm, 'contrast')[0, 0]),
            float(graycoprops(glcm, 'dissimilarity')[0, 0]),
            float(graycoprops(glcm, 'homogeneity')[0, 0]),
            float(graycoprops(glcm, 'energy')[0, 0]),
            float(graycoprops(glcm, 'correlation')[0, 0]),
            float(np.std(gray)), float(np.mean(gray))
        ]

    def extract_color_features(self, img):
        r, g, b = img[:,:,2], img[:,:,1], img[:,:,0]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        return [
            float(r.mean()), float(g.mean()), float(b.mean()),
            float(r.std()),  float(g.std()),  float(b.std()),
            float(np.corrcoef(r.flatten(), g.flatten())[0,1]),
            float(np.corrcoef(r.flatten(), b.flatten())[0,1]),
            float(np.corrcoef(g.flatten(), b.flatten())[0,1]),
            float(hsv[:,:,1].mean())
        ]

    def extract_face_features(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        left  = gray[:, :w//2]
        right = np.fliplr(gray[:, w//2:])
        mw = min(left.shape[1], right.shape[1])
        symmetry = float(np.mean(np.abs(
            left[:, :mw].astype(float) - right[:, :mw].astype(float)
        )))
        cy, cx = h//2, w//2
        d = max(20, min(h//4, w//4))
        patch = gray[max(0,cy-d):cy+d, max(0,cx-d):cx+d]
        return [
            symmetry,
            float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            float(cv2.blur(gray, (15, 15)).var()),
            float(patch.std()) if patch.size > 0 else 0.0,
            float(gray.mean()) / 255.0
        ]

    # ── NEW FEATURES (45) ───────────────────────────────────────────────

    def extract_fft_features(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
        fft_shift = np.fft.fftshift(np.fft.fft2(gray))
        magnitude = np.log1p(np.abs(fft_shift))
        h, w = magnitude.shape
        cy, cx = h//2, w//2
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
        r_low, r_high = min(h,w)//8, min(h,w)//4
        low_e  = magnitude[dist < r_low].mean()
        mid_e  = magnitude[(dist >= r_low) & (dist < r_high)].mean()
        high_e = magnitude[dist >= r_high].mean()
        total  = low_e + mid_e + high_e + 1e-10
        return [
            low_e, mid_e, high_e,
            low_e/total, high_e/total,
            float(magnitude.std()),
            float(magnitude.max() - magnitude.min()),
            float(np.sum(magnitude > magnitude.mean() + 2*magnitude.std()))
        ]

    def extract_benford_features(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).flatten()
        nonzero = gray[gray > 0]
        if len(nonzero) < 10:
            return [0.0, 0.0, 0.0]
        log_vals = np.log10(nonzero.astype(float) + 1e-10)
        first_digits = np.floor(10 ** (log_vals - np.floor(log_vals))).astype(int)
        first_digits = np.clip(first_digits, 1, 9)
        observed = np.bincount(first_digits, minlength=10)[1:10] / len(nonzero)
        expected = np.log10(1 + 1.0/np.arange(1, 10))
        deviation = float(np.sum(np.abs(observed - expected)))
        chi_sq    = float(np.sum((observed - expected)**2 / (expected + 1e-10)))
        return [deviation, chi_sq, float(np.max(np.abs(observed - expected)))]

    def extract_ela_features(self, img):
        import tempfile, os
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        try:
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
                tmp = f.name
            cv2.imwrite(tmp, gray, [cv2.IMWRITE_JPEG_QUALITY, 75])
            compressed = cv2.imread(tmp, cv2.IMREAD_GRAYSCALE)
            os.unlink(tmp)
            if compressed is None or compressed.shape != gray.shape:
                return [0.0]*5
            ela = np.abs(gray.astype(float) - compressed.astype(float))
            return [
                float(ela.mean()), float(ela.std()), float(ela.max()),
                float(np.percentile(ela, 95)),
                float(np.sum(ela > 10)) / ela.size
            ]
        except Exception:
            return [0.0]*5

    def extract_gan_artifact_features(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        diff_h = np.abs(np.diff(gray.astype(float), axis=0))
        diff_v = np.abs(np.diff(gray.astype(float), axis=1))
        min_h = min(len(diff_h[::2]), len(diff_h[1::2]))
        checker_h = float(np.mean(diff_h[::2][:min_h] - diff_h[1::2][:min_h])) if len(diff_h) > 2 else 0.0
        min_v = min(diff_v[:, ::2].shape[1], diff_v[:, 1::2].shape[1])
        checker_v = float(np.mean(diff_v[:, ::2][:, :min_v] - diff_v[:, 1::2][:, :min_v])) if diff_v.shape[1] > 2 else 0.0

        blur  = cv2.GaussianBlur(gray, (5,5), 0)
        noise = np.abs(gray.astype(float) - blur.astype(float))
        q1 = float(noise[:h//2, :w//2].std())
        q2 = float(noise[:h//2, w//2:].std())
        q3 = float(noise[h//2:, :w//2].std())
        q4 = float(noise[h//2:, w//2:].std())
        quads = np.array([q1, q2, q3, q4])
        noise_uniformity = float(1.0 - quads.std() / (quads.mean() + 1e-10))

        edges = cv2.Canny(gray, 50, 150).astype(float)
        if edges.sum() > 0:
            kernel = np.ones((5,5), np.float32) / 25
            edm = cv2.filter2D(edges, -1, kernel)
            edge_consistency = float(1.0 - edm.std() / (edm.mean() + 1e-10))
        else:
            edge_consistency = 0.0

        r = img[:,:,2].flatten().astype(float)
        g = img[:,:,1].flatten().astype(float)
        b = img[:,:,0].flatten().astype(float)
        rg_ind = float(1.0 - abs(np.corrcoef(r, g)[0,1]))
        rb_ind = float(1.0 - abs(np.corrcoef(r, b)[0,1]))

        power = np.abs(np.fft.fft2(gray))**2
        hf_power = float(power[h//4:3*h//4, w//4:3*w//4].sum() / (power.sum() + 1e-10))

        return [checker_h, checker_v, noise_uniformity, edge_consistency,
                rg_ind, rb_ind, hf_power, q1, q2, q3]

    def extract_color_coherence(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h_c = hsv[:,:,0].flatten().astype(float)
        s_c = hsv[:,:,1].flatten().astype(float)
        v_c = hsv[:,:,2].flatten().astype(float)

        h_hist, _ = np.histogram(h_c, bins=36, range=(0, 180))
        h_hist = h_hist / (h_hist.sum() + 1e-10)
        hue_entropy = float(-np.sum(h_hist * np.log2(h_hist + 1e-10)))

        oversaturated = float(np.sum(s_c > 200)) / len(s_c)
        v_skew = float(np.mean(((v_c - v_c.mean()) / (v_c.std() + 1e-10))**3))

        img_small = cv2.resize(img, (32, 32))
        unique_ratio = float(len(np.unique(img_small.reshape(-1,3), axis=0))) / (32*32)

        return [hue_entropy, float(s_c.mean()), float(s_c.std()),
                oversaturated, v_skew, unique_ratio]

    def extract_edge_quality(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        e_low  = cv2.Canny(gray, 30,  90).astype(float)
        e_high = cv2.Canny(gray, 100, 200).astype(float)
        ratio  = float(e_low.sum() / (e_high.sum() + 1e-10))

        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
        angles = np.arctan2(gy, gx)
        a_hist, _ = np.histogram(angles, bins=36, range=(-np.pi, np.pi))
        a_hist = a_hist / (a_hist.sum() + 1e-10)
        dir_entropy = float(-np.sum(a_hist * np.log2(a_hist + 1e-10)))

        grad_mag = np.sqrt(gx**2 + gy**2)
        return [ratio, dir_entropy, float(grad_mag.mean()), float(grad_mag.std())]

    def extract_statistical_features(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
        mean, std = gray.mean(), gray.std() + 1e-10
        skew = float(np.mean(((gray - mean)/std)**3))
        kurt = float(np.mean(((gray - mean)/std)**4)) - 3

        h, w = gray.shape
        block_h = float(np.mean(np.abs(np.diff(gray[::8,:], axis=0)))) if h >= 8 else 0.0
        block_v = float(np.mean(np.abs(np.diff(gray[:,::8], axis=1)))) if w >= 8 else 0.0

        kernel = np.ones((7,7)) / 49.0
        lm  = cv2.filter2D(gray, -1, kernel)
        lm2 = cv2.filter2D(gray**2, -1, kernel)
        local_std = np.sqrt(np.maximum(lm2 - lm**2, 0))
        rich = float(np.mean(local_std > 10))

        hist, _ = np.histogram(gray, bins=64, range=(0,256))
        hist = hist / (hist.sum() + 1e-10)
        p_entropy = float(-np.sum(hist * np.log2(hist + 1e-10)))

        flat = (gray / (gray.max() + 1e-10) * 63).astype(np.uint8)
        glcm = graycomatrix(flat, [1], [0], levels=64, normed=True)
        g_entropy = float(-np.sum(glcm * np.log2(glcm + 1e-10)))

        return [skew, kurt, block_h, block_v, rich, p_entropy, g_entropy,
                float(local_std.mean()), float(local_std.std())]

    # ── MASTER EXTRACTION ───────────────────────────────────────────────

    def extract_from_array(self, img, size=224):
        """Extract all 90 features from a BGR numpy array."""
        img = cv2.resize(img, (size, size))
        feats = []
        feats.extend(self.extract_dct_features(img))
        feats.extend(self.extract_noise_features(img))
        feats.extend(self.extract_texture_features(img))
        feats.extend(self.extract_color_features(img))
        feats.extend(self.extract_face_features(img))
        feats.extend(self.extract_fft_features(img))
        feats.extend(self.extract_benford_features(img))
        feats.extend(self.extract_ela_features(img))
        feats.extend(self.extract_gan_artifact_features(img))
        feats.extend(self.extract_color_coherence(img))
        feats.extend(self.extract_edge_quality(img))
        feats.extend(self.extract_statistical_features(img))
        arr = np.array(feats, dtype=np.float64)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def extract_all(self, img_path, size=224):
        """Extract all 90 features from an image file path."""
        img = cv2.imread(img_path)
        if img is None:
            return None
        return self.extract_from_array(img, size)
