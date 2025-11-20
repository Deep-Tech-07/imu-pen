import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import pickle
import math

@dataclass
class StrokeTemplate:
    label: str
    points: List[Tuple[float, float]]
    meta: Dict = None

class CharacterRecognizer:
    def __init__(self, resample_points: int = 64):
        self.resample_points = resample_points
        self.templates = []
        self.label_counts = {}

    def add_raw_stroke(self, stroke_samples: List[Dict], label: str):
        if not stroke_samples or len(stroke_samples) < 8:
            return
        points3d = self._integrate_accel(stroke_samples)
        self._add_3d_points(points3d, label)

    def add_3d_stroke(self, points3d: List[Tuple[float, float, float]], label: str):
        self._add_3d_points(points3d, label)

    def recognize(self, stroke_samples: List[Dict]) -> Optional[Dict]:
        if not self.templates or not stroke_samples or len(stroke_samples) < 8:
            return None
        candidate3d = self._integrate_accel(stroke_samples)
        candidate2d = self._prepare_2d(candidate3d)
        if candidate2d is None:
            return None
        distances = []
        for tmpl in self.templates:
            d = self._dtw_distance(candidate2d, tmpl.points)
            distances.append((tmpl.label, d))
        distances.sort(key=lambda x: x[1])
        best_label, best_dist = distances[0]
        second_dist = distances[1][1] if len(distances) > 1 else best_dist * 1.5
        separation = max(0.0, (second_dist - best_dist) / (second_dist + 1e-6))
        confidence = 1.0 / (1.0 + best_dist) * (0.5 + 0.5 * separation)
        return {
            'label': best_label,
            'confidence': confidence,
            'distances': distances[:5],
            'sequence': candidate2d
        }

    def save_library(self, path: str):
        data = {
            'templates': [{'label': t.label, 'points': t.points, 'meta': t.meta or {}} for t in self.templates],
            'label_counts': self.label_counts,
            'resample_points': self.resample_points
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def load_library(self, path: str):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.templates = [StrokeTemplate(t['label'], t['points'], t.get('meta', {})) for t in data['templates']]
        self.label_counts = data.get('label_counts', {})
        self.resample_points = data.get('resample_points', 64)

    def list_labels(self) -> Dict[str, int]:
        return dict(self.label_counts)

    def _add_3d_points(self, points3d: List[Tuple[float, float, float]], label: str):
        if not points3d or len(points3d) < 8:
            return
        points2d = self._prepare_2d(points3d)
        if points2d is None:
            return
        template = StrokeTemplate(label=label, points=points2d, meta={})
        self.templates.append(template)
        self.label_counts[label] = self.label_counts.get(label, 0) + 1

    def _integrate_accel(self, samples: List[Dict]) -> List[Tuple[float, float, float]]:
        if not samples:
            return []
        positions = []
        vel_x = vel_y = vel_z = 0.0
        pos_x = pos_y = pos_z = 0.0
        for sample in samples:
            ax = sample.get('accel_x', 0.0)
            ay = sample.get('accel_y', 0.0)
            az = sample.get('accel_z', 0.0) - 9.81
            dt = 0.01
            vel_x += ax * dt
            vel_y += ay * dt
            vel_z += az * dt
            pos_x += vel_x * dt
            pos_y += vel_y * dt
            pos_z += vel_z * dt
            positions.append((pos_x, pos_y, pos_z))
        return positions

    def _prepare_2d(self, points3d: List[Tuple[float, float, float]]) -> Optional[List[Tuple[float, float]]]:
        if len(points3d) < 3:
            return None
        points = np.array(points3d)
        try:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            proj = pca.fit_transform(points)
        except:
            proj = points[:, :2]
        proj = proj - proj.mean(axis=0)
        span = np.ptp(proj, axis=0)
        span = np.maximum(span, 1e-6)
        proj = proj / span
        resampled = self._resample(proj)
        return [(float(x), float(y)) for x, y in resampled]

    def _resample(self, points: np.ndarray) -> np.ndarray:
        if len(points) <= 1:
            return np.zeros((self.resample_points, 2))
        diffs = np.diff(points, axis=0)
        dists = np.sqrt(np.sum(diffs**2, axis=1))
        cumlen = np.concatenate([[0], np.cumsum(dists)])
        total_len = cumlen[-1]
        if total_len == 0:
            return np.tile(points[0], (self.resample_points, 1))
        target = np.linspace(0, total_len, self.resample_points)
        n = len(points)
        new_pts = []
        for t in target:
            idx = np.searchsorted(cumlen, t) - 1
            idx = max(0, min(idx, n - 2))
            t0 = cumlen[idx]
            t1 = cumlen[idx + 1]
            ratio = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            p = points[idx] * (1 - ratio) + points[idx + 1] * ratio
            new_pts.append(p)
        return np.vstack(new_pts)

    def _dtw_distance(self, seq_a: List[Tuple[float, float]], seq_b: List[Tuple[float, float]]) -> float:
        A = np.array(seq_a)
        B = np.array(seq_b)
        n, m = A.shape[0], B.shape[0]
        dtw = np.full((n + 1, m + 1), np.inf)
        dtw[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = np.linalg.norm(A[i - 1] - B[j - 1])
                dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
        return dtw[n, m] / (n + m)
