I will now execute the approved plan to refactor the baseline code.

### Execution Steps:

1.  **Refactor `baselines/rgb/classical/hough_transform.py`**:
    *   Modify `process_single_image` to calculate dynamic center from image shape if not provided in metadata.
    *   Implement adaptive Hough parameters (`minRadius`, `maxRadius`, `minDist`) based on image dimensions.
    *   Replace the broad `try...except` block with specific exception handling and logging.
    *   Fix the `calibrator` logic (though currently disabled, it should be correct).

2.  **Refactor `baselines/rgb/dl/cnn_framework.py`**:
    *   Add `target_range` and `physics_norm_range` arguments to `run_dl_baseline` and pass them to `denormalize` and `get_physics_vec`.
    *   Update `create_model` call to accept `in_channels` dynamically based on `mode`.
    *   Allow variable input resolution.

3.  **Verification**:
    *   Since I cannot run full training, I will verify the code syntax and ensure the refactored functions can be imported and initialized.

I will start by refactoring the Hough Transform script.
