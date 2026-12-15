from tools.benchmark_vietocr import edit_distance, metric_summary


def test_edit_distance_and_metric_summary() -> None:
    assert edit_distance("abc", "axc") == 1
    rows = [
        {
            "ground_truth": "Tiếng Việt 12",
            "prediction": "Tieng Viet 12",
        },
        {
            "ground_truth": "ĐẾN",
            "prediction": "ĐẾN",
        },
    ]
    metrics = metric_summary(rows, "prediction")
    assert metrics["samples"] == 2
    assert metrics["exact_line_accuracy"] == 0.5
    assert metrics["digit_line_exact_accuracy"] == 1.0
    assert metrics["diacritic_lines"] == 2
