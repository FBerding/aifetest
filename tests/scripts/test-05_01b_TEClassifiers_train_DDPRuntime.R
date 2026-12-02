devtools::load_all()

# config------------------------------------------------------------------------
object_class_names <- get_TEClassifiers_class_names(super_class = "ClassifiersBasedOnTextEmbeddings")
object_class_names <- setdiff(x = object_class_names, y = c("TEClassifierProtoNet", "TEClassifierRegular"))

max_samples <- 20
max_samples_CI <- 2

max_samples_training <- 1
max_samples_training_CI <- 1

class_range <- c(2, 3)

prob_precision <- 1e-4

# SetUp-------------------------------------------------------------------------
# Set paths
root_path_general_data <- testthat::test_path("test_data/Embeddings")

create_dir(testthat::test_path("test_artefacts"), FALSE)
root_path_results <- testthat::test_path("test_artefacts/TEClassifiers_core")
create_dir(root_path_results, FALSE)
root_path_feature_extractor <- testthat::test_path("test_data_tmp/classifier/feature_extractor_pytorch")

# SetUp datasets
# Disable tqdm progressbar
transformers$logging$disable_progress_bar()
datasets$disable_progress_bars()

# Load test data-----------------------------------------------------------------
test_data <- get_test_data_for_classifiers(
  class_range = class_range,
  path_test_embeddings = paste0(root_path_general_data, "/imdb_embeddings")
)

target_data <- test_data$target_data
target_levels <- test_data$target_levels
test_embeddings_large <- test_data$test_embeddings_large
test_embeddings <- test_data$test_embeddings
test_embeddings_reduced <- test_data$test_embeddings_reduced
test_embeddings_reduced_LD <- test_data$test_embeddings_reduced_LD
test_embeddings_single_case <- test_data$test_embeddings_single_case
test_embeddings_single_case_LD <- test_data$test_embeddings_single_case_LD

# Load feature extractors-------------------------------------------------------
# devtools::load_all()
feature_extractor <- NULL
if (file.exists(root_path_feature_extractor)) {
  feature_extractor <- load_from_disk(root_path_feature_extractor)
} else {
  feature_extractor <- NULL
}
# feature_extractor$extract_features_large(data_embeddings = test_embeddings$convert_to_LargeDataSetForTextEmbeddings(),batch_size = 2,trace=TRUE)
# feature_extractor$extract_features_large()


# =============================================================================
# Setup logging
# =============================================================================
package_root_dir <- getwd()
scripts_dir <- paste0(package_root_dir, "/tests/scripts")
scripts_logging_dir <- paste0(scripts_dir, "/logging")
create_dir(scripts_logging_dir, FALSE)


aife$logging_utils$setup_logging(
  level = "info",
  progress_bar = FALSE,
  logging_filepath = file.path(scripts_logging_dir, "main.log"),
  datasets_verbosity = "error",
  transformers_verbosity = "error",
  codecarbon_verbosity = "error"
)

# =============================================================================
# Package loading (for DDP)
# =============================================================================
python_path <- system.file(package = "aifeducation")

reticulate::py_run_string(
  sprintf(
    "import sys; sys.path.insert(0, %s)",
    jsonlite::toJSON(python_path, auto_unbox = TRUE)
  )
)

# =============================================================================
# Quick settings of parameters
# =============================================================================

ml_trace <- 1

# Tests------------------------------------------------------------------------

# Create combinations for the training configuration
log_dir <- paste0(root_path_results, "/", generate_id(5))
create_dir(log_dir, trace = FALSE)

for (object_class_name in object_class_names) {
  max_j = check_adjust_n_samples_on_CI(n_samples_requested = max_samples_training, n_CI = max_samples_training_CI)
  for (j in 1:max_j) {
    cat(sprintf("\n[%s] Progress: %d / %d\n", object_class_name, j, max_j))
    # Test for different number of classes
    n_classes <- sample(class_range, size = 1L)

    if (object_class_name == "TEClassifierSequential" && j <= 1) {
      use_pl <- TRUE
      tf_n_layers <- 0L
      ng_conv_n_layers <- 0L
      rec_n_layers <- 0L
      dense_n_layers <- 1L
      lr_min=0.0
    } else {
      use_pl <- FALSE
      tf_n_layers <- NULL
      ng_conv_n_layers <- NULL
      rec_n_layers <- NULL
      dense_n_layers <- NULL
      lr_min=1e-4
    }

    if (object_class_name == "TEClassifierParallel" && j <= 1) {
      use_sc <- TRUE
    } else {
      use_sc <- FALSE
    }

    # Config sample
    test_combination <- generate_args_for_tests(
      object_name = object_class_name,
      method = "configure",
      var_objects = list(
        feature_extractor = feature_extractor
      ),
      necessary_objects = list(
        text_embeddings = test_embeddings,
        target_levels = target_levels[[n_classes]]
      ),
      var_override = list(
        name = NULL,
        label = "Classifier for Estimating a Postive or Negative Rating of Movie Reviews",
        trace = random_bool_on_CI(),
        tf_n_layers = tf_n_layers,
        ng_conv_n_layers = ng_conv_n_layers,
        rec_n_layers = rec_n_layers,
        dense_n_layers = dense_n_layers,
        lr_min=lr_min
      )
    )

    # traing config sample
    train_args_combinations <- generate_args_for_tests(
      object_name = object_class_name,
      method = "train",
      var_objects = list(),
      necessary_objects = list(
        data_embeddings = test_embeddings,
        data_targets = target_data[[n_classes]]
      ),
      var_override = list(
        name = NULL,
        label = "Classifier for Estimating a Postive or Negative Rating of Movie Reviews",
        use_pl=use_pl,
        use_sc=use_sc,
        trace = random_bool_on_CI(),
        log_dir = log_dir,
        ml_trace = ml_trace
      )
    )
    train_args_combinations$ddp_use = TRUE

    # Create test object with a given combination of args
    classifier <- NULL
    gc()
    classifier <- create_object(object_class_name)
    suppressMessages(
      do.call(
        what = classifier$configure,
        args = test_combination
      )
    )

    # Training
    do.call(
      what = classifier$train,
      args = train_args_combinations
    )
  }
}

# Clean Directory--------------------------------------------------------------
if (dir.exists(root_path_results)) {
  unlink(
    x = root_path_results,
    recursive = TRUE
  )
}

