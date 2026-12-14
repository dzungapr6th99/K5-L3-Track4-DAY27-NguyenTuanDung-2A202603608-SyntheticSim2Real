"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if int(np.sum(m)) > 0:
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0 <= alpha <= 0.95:
        raise ValueError("alpha must be in [0, 0.95]")
    budget = len(real_y)
    if alpha == 0 or not len(synth_y):
        return real_X.copy(), real_y.copy(), np.ones(budget)
    weights = np.concatenate([
        np.full(budget, 1.0 - alpha),
        np.full(len(synth_y), alpha * budget / len(synth_y)),
    ])
    return np.vstack([real_X, synth_X]), np.concatenate([real_y, synth_y]), weights


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    def guard(row):
        return row.get("day_clear_f1", row["day_clear_recall"])

    rows = sorted(sweep_rows, key=lambda row: row["alpha"])
    base = rows[0]
    min_f1 = guard(base) - max_day_drop
    min_recall = base["day_clear_recall"] - max_day_drop
    eligible, rejected = [], []
    for row in rows:
        if guard(row) + 1e-12 >= min_f1 and row["day_clear_recall"] + 1e-12 >= min_recall:
            eligible.append(row)
        else:
            rejected.append(row["alpha"])
    peak = max(row["night_rain_recall"] for row in eligible)
    best = next(row for row in eligible if row["night_rain_recall"] >= peak - 1e-9)
    return {
        "selected_alpha": best["alpha"],
        "baseline_day_clear_f1": guard(base),
        "min_allowed_day_clear_f1": min_f1,
        "selected_night_rain_recall": best["night_rain_recall"],
        "selected_day_clear_f1": guard(best),
        "selected_day_clear_recall": best["day_clear_recall"],
        "eligible_alphas": [row["alpha"] for row in eligible],
        "rejected_alphas": rejected,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    day_neg = (slice_ids == 0) & (y_true == 0)
    night = slice_ids == 3
    positive = night & (y_true == 1)
    rows = []
    for step in range(15, 86, 5):
        threshold = step / 100
        pred = y_prob >= threshold
        tp = int((positive & pred).sum())
        denom = int(positive.sum() + (night & pred).sum())
        rows.append({
            "threshold": threshold,
            "night_rain_f1": 2 * tp / max(1, denom),
            "night_rain_recall": tp / max(1, int(positive.sum())),
            "day_clear_fpr": float(pred[day_neg].mean()) if day_neg.any() else 0.0,
        })
    limit = max(max_day_fpr, min(r["day_clear_fpr"] for r in rows))
    valid = [r for r in rows if r["day_clear_fpr"] <= limit]
    peak = max(r["night_rain_f1"] for r in valid)
    ties = [r for r in valid if r["night_rain_f1"] >= peak - 1e-9]
    return min(ties, key=lambda r: abs(r["threshold"] - 0.5))


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import train_detector_head
    from starter import audit, curation, label_trust, sim_adapt

    trusted, _ = label_trust.filter_label_trust(gen_pack)
    keep, _ = curation.dedup_and_decontaminate(gen_pack["emb"], trusted, real_val_X)
    gx, gy = gen_pack["emb"][keep], gen_pack["label"][keep]
    sx, sy, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    if len(sx) and len(real_unlabeled_nr):
        gap = sim_adapt.estimate_real_gap(sx, real_unlabeled_nr)
        # Average over independent dropout masks before weighting the resulting pool.
        sx = np.vstack([sim_adapt.apply_targeted_dr(sx, gap, seed=i) for i in range(4)])
        sy = np.tile(sy, 4)

    def metrics(probs, threshold):
        return audit.slice_metrics(real_val_y, probs, real_val_slices, threshold)["per_slice"]

    base = train_detector_head(real_train_X, real_train_y)
    base_p = base.predict_proba(real_val_X)
    day_floor = metrics(base_p, 0.5)["day_clear"]["f1"] - 0.015
    best_score = -np.inf
    best = {"w": base.w, "b": base.b, "threshold": 0.5}

    # Compare sources separately in case one is unreliable. Keep training mass fixed.
    sources = [(gx, gy), (sx, sy), (np.vstack([gx, sx]), np.concatenate([gy, sy]))]
    for source_index, (x, y) in enumerate(sources):
        for alpha in (0.0, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.65):
            if (not alpha and source_index > 0) or (alpha and not len(y)):
                continue
            xm, ym, weights = make_same_budget_mix(real_train_X, real_train_y, x, y, alpha)
            if alpha:
                # Temper class imbalance without giving rare examples unlimited weight.
                counts = np.bincount(y.astype(int), minlength=2)
                synth_weights = weights[len(real_train_y):]
                synth_weights /= np.sqrt(counts[y.astype(int)])
                synth_weights *= alpha * len(real_train_y) / synth_weights.sum()

                # Keep real night observations influential even under a large sim pool.
                real_weights = weights[:len(real_train_y)]
                real_weights[real_train_slices == 3] *= 3
                real_weights *= (1 - alpha) * len(real_train_y) / real_weights.sum()
            model = train_detector_head(xm, ym, weights) if alpha else base
            probs = model.predict_proba(real_val_X)
            ece = expected_calibration_error(real_val_y, probs)
            for step in range(25, 76, 5):
                threshold = step / 100
                scores = metrics(probs, threshold)
                if scores["day_clear"]["f1"] < day_floor:
                    continue
                score = scores["night_rain"]["f1"] - 2 * max(0, ece - 0.04)
                score -= 0.05 * abs(threshold - 0.5) + 0.01 * alpha
                if score > best_score:
                    best_score = score
                    best = {"w": model.w, "b": float(model.b), "threshold": threshold}
    return best
