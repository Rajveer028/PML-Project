#############################################
# Practical Machine Learning – Final Project
# Coursera Assignment Script
#############################################

## --- Step 1: Install & Load Packages ---
install.packages(c("caret", "randomForest", "gbm", "dplyr"), repos = "https://cloud.r-project.org")

library(caret)
library(randomForest)
library(gbm)
library(dplyr)

set.seed(123)  # For reproducibility

## --- Step 2: Download & Load Data ---
train_url <- "https://d396qusza40orc.cloudfront.net/predmachlearn/pml-training.csv"
test_url  <- "https://d396qusza40orc.cloudfront.net/predmachlearn/pml-testing.csv"

train_raw <- read.csv(train_url, na.strings = c("NA", "#DIV/0!", ""))
test_raw  <- read.csv(test_url, na.strings = c("NA", "#DIV/0!", ""))

cat("✅ Data loaded successfully.\n")
cat("Training data dimensions:", dim(train_raw), "\n")
cat("Testing data dimensions:", dim(test_raw), "\n")

## --- Step 3: Data Cleaning ---
# Remove columns with too many NAs
na_fraction <- colSums(is.na(train_raw)) / nrow(train_raw)
train_clean <- train_raw[, na_fraction < 0.5]

# Drop identifiers and timestamps
drops <- c("X","user_name","raw_timestamp_part_1","raw_timestamp_part_2",
           "cvtd_timestamp","new_window","num_window")
train_clean <- train_clean[, !(names(train_clean) %in% drops)]

# Restore target variable
train_clean$classe <- train_raw$classe

cat("Cleaned training data dimensions:", dim(train_clean), "\n")

## --- Step 4: Split into Training and Validation Sets ---
inTrain <- createDataPartition(train_clean$classe, p = 0.75, list = FALSE)
training <- train_clean[inTrain, ]
validation <- train_clean[-inTrain, ]

cat("Training set:", dim(training), "Validation set:", dim(validation), "\n")

## --- Step 5: Train Random Forest Model ---
control <- trainControl(method = "cv", number = 3, verboseIter = FALSE)
model_rf <- train(classe ~ ., data = training, method = "rf", trControl = control)

cat("\n✅ Random Forest model trained successfully.\n")

## --- Step 6: Evaluate Model ---
pred_rf <- predict(model_rf, validation)
conf_rf <- confusionMatrix(as.factor(pred_rf), as.factor(validation$classe))  # fixed error

cat("\n📊 Confusion Matrix (Validation):\n")
print(conf_rf)

accuracy <- conf_rf$overall["Accuracy"]
out_of_sample_error <- 1 - accuracy

cat("\nModel Accuracy:", round(accuracy, 4), "\n")
cat("Estimated Out-of-Sample Error:", round(out_of_sample_error, 4), "\n")

## --- Step 7: Predict the 20 Test Cases ---
# Align test columns with training predictors
test_clean <- test_raw[, names(test_raw) %in% names(training)]
test_clean <- test_clean[, names(training)[names(training) != "classe"]]

predictions <- predict(model_rf, test_raw)

cat("\n✅ Predictions for 20 test cases:\n")
print(predictions)

## --- Step 8: Write Prediction Files for Submission ---
pml_write_files <- function(x) {
  n <- length(x)
  for (i in 1:n) {
    filename <- paste0("problem_id_", i, ".txt")
    write.table(x[i], file = filename, quote = FALSE, row.names = FALSE, col.names = FALSE)
  }
}

pml_write_files(predictions)
cat("\n🎯 Done! Prediction files (problem_id_1.txt ... problem_id_20.txt) created in your Files pane.\n")
