source_url <- paste0("https://raw.githubusercontent.com/danieledurante/ESBM/",
                     "7310c81774ee8428ba94a68b069f1f0e60f99b95/Application/crime_net.RData")
source_md5 <- "ada5c3d0f599a4cd82c1c934bae7e19a"

read_infinito <- function() {
  path <- "data/raw/crime_net.RData"
  if (!file.exists(path)) {
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    temporary <- tempfile(tmpdir = dirname(path))
    on.exit(unlink(temporary), add = TRUE)
    download.file(source_url, temporary, mode = "wb", quiet = TRUE)
    stopifnot(unname(tools::md5sum(temporary)) == source_md5)
    stopifnot(file.rename(temporary, path))
  }
  stopifnot(unname(tools::md5sum(path)) == source_md5)
  input <- new.env(parent = emptyenv())
  load(path, envir = input)
  y <- unname(input$Y)
  stopifnot(identical(dim(y), c(84L, 84L)), isSymmetric(y),
            all(y %in% 0:1), all(diag(y) == 0),
            all(input$Role %in% c("boss", "aff")), length(input$Locale) == 84L)
  list(y = y, lead = unname(as.numeric(input$Role == "boss")),
       locale = unname(input$Locale))
}

dyads <- function(n) which(upper.tri(matrix(FALSE, n, n)), arr.ind = TRUE)

graph_matrix <- function(values, pairs, n, diagonal = 0) {
  matrix <- matrix(diagonal, n, n)
  matrix[pairs] <- matrix[pairs[, 2:1, drop = FALSE]] <- values
  matrix
}

make_split <- function(n, seed, validation = .10, test = .20) {
  set.seed(seed)
  total <- choose(n, 2)
  order <- sample.int(total)
  validation_size <- floor(total * validation)
  test_size <- floor(total * test)
  fold <- rep("train", total)
  fold[order[seq_len(validation_size)]] <- "validation"
  fold[order[validation_size + seq_len(test_size)]] <- "test"
  fold
}

make_input <- function(data, fold) {
  n <- nrow(data$y)
  pairs <- dyads(n)
  observed <- fold == "train"
  outcomes <- data$y[pairs]
  outcomes[!observed] <- NA_real_
  list(n = n, pairs = pairs, m = length(outcomes), y = outcomes,
       mat = graph_matrix(outcomes, pairs, n), observed = observed,
       lead = data$lead, x = rowSums(matrix(data$lead[pairs], ncol = 2L)))
}

