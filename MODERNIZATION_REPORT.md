# Modernization report (work in progress)

Modern TensorFlow/Keras; update optimizer, callback, prediction and model APIs; deterministic offline image/text fixtures in CI. Intermediate-output Keras models replace Keract. The image classifier and transfer-learning examples use local datasets supplied by the user or generated fixtures; synthetic images do not represent medical data or model accuracy.
Direct-cell smoke tests are diagnostic only, and outstanding API/data compatibility fixes may be required.

## Regression gate
Python 3.12 and 3.13 GitHub Actions matrix installs requirements, runs pytest, executes every notebook in a fresh kernel, and uploads executed notebooks. No failing notebook is silently excluded. Reduced training budgets and generated data test execution, not model quality.

**Draft: do not merge until both CI jobs are green and any reported failures have been corrected.**

NumPy is constrained below 2.6 because TensorFlow 2.22.1 failed to import with 2.6.0 in the hosted TensorFlow_Basics CI.
