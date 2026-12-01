"""Validation helper, not a simulator or a replacement reward implementation."""
import math


def validate_result(result):
    if not isinstance(result, dict) or not isinstance(result.get("status"), str) or not result["status"]:
        raise ValueError("EDA result requires a string status")
    if result["status"] != "success":
        if not isinstance(result.get("err_msg"), str):
            raise ValueError("EDA failure requires err_msg")
        return result
    info = result.get("cov_info")
    if not isinstance(info, dict):
        raise ValueError("Successful EDA requires cov_info")
    summary = info.get("summary")
    if not isinstance(summary, list) or not summary or not isinstance(summary[0], dict):
        raise ValueError("Successful EDA requires a coverage summary")
    value = summary[0].get("Overall Average")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Coverage must be numeric")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Coverage must be finite and normalized to [0, 1]")
    return result
