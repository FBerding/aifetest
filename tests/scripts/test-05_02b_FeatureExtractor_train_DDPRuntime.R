devtools::load_all()

# SetUp-------------------------------------------------------------------------
# Set paths
root_path_general_data <- testthat::test_path("test_data/Embeddings")
create_dir(testthat::test_path("test_artefacts"), FALSE)

# SetUp datasets
# Disable tqdm progressbar
transformers$logging$disable_progress_bar()
datasets$disable_progress_bars()

# load data for test
# object is imdb_embeddings
imdb_embeddings <- load_from_disk(paste0(root_path_general_data, "/imdb_embeddings"))

dataset_list <- list(
  "EmbeddedText" = imdb_embeddings,
  "LargeDataSetForTextEmbeddings" = imdb_embeddings$convert_to_LargeDataSetForTextEmbeddings()
)

# config
ml_frameworks <- c("pytorch")

method_list <- list(
  "pytorch" = c("Dense", "Conv")
)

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

# Start tests--------------------------------------------------------------------
for (framework in ml_frameworks) {
  for (data_type in names(dataset_list)) {
    for (method in method_list[[framework]]) {
      # Create----------------------------------------------------------------
      extractor <- TEFeatureExtractor$new()
      extractor$configure(
        name = "Test_extractor",
        label = "Test Extractor",
        text_embeddings = dataset_list[[data_type]],
        features = 128L,
        fe_type = method,
        orthogonal_method = "None",
        te_n_layers = 2L,
        noise_factor = 0.2
      )

      # Train-----------------------------------------------------------------
      extractor$train(
        data_embeddings = dataset_list[[data_type]],
        data_val_size = 0.25,
        fe_loss_type = "InfoVAELoss",
        sustain_track = TRUE,
        sustain_iso_code = "DEU",
        sustain_region = NULL,
        sustain_interval = 15,
        sustain_log_level = "error",
        epochs = 2,
        patience = 2L,
        batch_size = 100,
        trace = random_bool_on_CI(),
        ml_trace = ml_trace,
        ddp_use = TRUE
      )
    }
  }
}
