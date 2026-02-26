from verl.utils.reward_score.gsm8k import compute_score as gsm8k_compute_score

def compute_score(solution_str, ground_truth, **kwargs):
    """
    Wrapper for GSM8K compute_score that ignores additional arguments 
    (like data_source, extra_info) passed by NaiveRewardManager.
    """
    return gsm8k_compute_score(solution_str, ground_truth)
