# Guards

A guard is a promise about a mistake the library stops. Each one is proven by
tests marked `@pytest.mark.guard("Gn")` in `tests/python`, and the suite fails
if a guard loses its last test. The table names the main one.

| ID | Promise | Proving test |
|---|---|---|
| G1 | Preprocessing is fitted on `train` only | `test_dataset_preprocess.py::test_altering_held_out_rows_leaves_fitted_statistics_unchanged` |
| G2 | A dataset is split once, and preprocessing needs a split | `test_leakage_scenarios.py::test_splitting_an_already_split_dataset_is_stopped` |
| G3 | `fit` never reads `test` | `test_model_guards.py::test_corrupting_the_test_rows_after_fit_changes_nothing` |
| G4 | Duplicate rows across train and test are reported | `test_dataset_duplicates.py::test_rows_copied_across_train_and_test_are_counted` |
| G5 | Classification splits are stratified and keep every class | `test_dataset_stratify.py::test_a_class_too_rare_for_every_split_is_refused` |
| G6 | Labels are encoded in one place | `test_leakage_scenarios.py::test_text_labels_survive_splitting_and_preprocessing` |
| G7 | Inputs are validated at one gate | `test_check_array.py::test_malformed_input_is_refused` |
| G8 | Models refuse mismatched columns | `test_model_predict_input.py::test_predict_refuses_reordered_column_names` |
| G9 | Unfitted use fails loudly | `test_model_guards.py::test_every_model_refuses_to_predict_before_fit` |
| G10 | Nothing is mutated behind your back | `test_dataset.py::test_editing_the_callers_arrays_does_not_reach_the_dataset` |
| G11 | Results are reproducible | `test_neural_net_reproducibility.py::test_the_same_seed_gives_identical_weights_and_history` |
| G12 | Divergence is an error | `test_neural_net_divergence.py::test_an_exploding_learning_rate_raises_naming_epoch_and_batch` |
| G13 | The task type is never guessed in ambiguous cases | `test_dataset_task.py::test_floats_with_few_values_need_an_explicit_task` |
| G14 | Saved models are complete and safe | `test_neural_net_persistence.py::test_built_in_layers_load_and_predict_bit_identically` |
| G15 | Evaluating on the training split is refused, and reusing the test split warns | `test_model_guards.py::test_scoring_on_the_training_rows_is_stopped` |
| G16 | Missing values are explicit | `test_model_guards.py::test_allow_nan_matches_the_nan_support_table` |
| G17 | Preprocessing travels with the model | `test_model_guards.py::test_raw_rows_and_the_preprocessed_split_get_the_same_predictions` |
| G18 | A model fitted elsewhere is marked, never passed off as checked | `test_compare_elsewhere.py::test_a_model_fitted_elsewhere_is_marked_as_unchecked` |
