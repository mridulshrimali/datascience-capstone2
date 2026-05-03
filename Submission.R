########################################################################
# Install required libraries                                           #
########################################################################
if(!require(tidyverse)) install.packages("tidyverse", repos = "http://cran.us.r-project.org")
if(!require(dplyr)) install.packages("dplyr", repos = "http://cran.us.r-project.org")
if(!require(data.table)) install.packages("data.table", repos = "http://cran.us.r-project.org")
if(!require(gridExtra)) install.packages("gridExtra", repos = "http://cran.us.r-project.org")
if(!require(patchwork)) install.packages("patchwork", repos = "http://cran.us.r-project.org")
if(!require(caret)) install.packages("caret", repos = "http://cran.us.r-project.org")
if(!require(randomForest)) install.packages("randomForest", repos = "http://cran.us.r-project.org")

library(dplyr)
library(tidyverse)
library(data.table)
library(gridExtra)
library(patchwork)
library(caret)
library(randomForest)

options(digits = 3)
options(timeout = 120)

########################################################################
# Source data from CFPB site for HMDA LAR                              #
########################################################################

# LAR (Loan Applications) Data 
# https://files.ffiec.cfpb.gov/modified-lar/combined-mlar/2025/2025_combined_mlar_header.zip
#

zipfile <- "2025_combined_mlar_header.zip"
# Downloads file in repository directory, if not already present.
if(!file.exists(zipfile))
  download.file("https://files.ffiec.cfpb.gov/modified-lar/combined-mlar/2025/2025_combined_mlar_header.zip",zipfile)

# Unzip to txt file.
txtfile <- "2025_combined_mlar_header.txt"
if(!file.exists(txtfile))
  unzip(zipfile,txtfile)

# Read header information
names(read.table(txtfile, header = TRUE, nrows = 1, sep = "|"))

# Select columns to extract, filter unwanted data elements.
columns <- c("lei","loan_type","loan_purpose","preapproval","occupancy_type","loan_amount","action_taken",
             "state_code","income", "lien_status","debt_to_income_ratio",
              "combined_loan_to_value_ratio","open_end_line_of_credit","property_value",
             "reverse_mortgage","business_or_commercial_purpose")

# Read LAR Data from txt file in full one-shot.
lardata <- fread(txtfile, sep = "|", select = columns, header = TRUE)


# Remove observations that does not align with objective of forward, first lien, residential mortgages
lardata <- lardata %>% 
    filter(business_or_commercial_purpose == '2' & 
          reverse_mortgage == '2' & 
          open_end_line_of_credit == '2' & 
          lien_status == '1' &
          preapproval == '2' &
          action_taken %in% c('1','2','3','6','7','8')) %>%
    select( -business_or_commercial_purpose, -reverse_mortgage,-open_end_line_of_credit, -lien_status, -preapproval)

# Review data characteristics. 
summary(lardata)
n_distinct(lardata$lei)
colSums(is.na(lardata))


##########################################################################
# Data transformations and cleaning                                      #
##########################################################################

# Remove null property_values, null income, income above $10mn and negative income values.
# Create decision (2 level factor) variable, extract bin information from debt_to_income_ratio,
# get mid-value for DTI bins, add jitter so data can be spared out for KNN and RF algorithms.
# Remove outliers null debt_to_income and null LTV values.

lardata <- lardata %>% 
  filter( !is.na(property_value) &
    !is.na(income) & 
    !income > 100000 & 
    !income < 0 ) %>%
  mutate( Decision = factor(if_else(action_taken %in% c('1','2','8'), 1,0)),
    debt_to_income_ratio = sapply(str_extract_all(debt_to_income_ratio,"\\d+\\.?\\d*"),function(x) mean(as.numeric(x))),
    loan_amount = as.numeric(loan_amount/1000),
    property_value = as.numeric(property_value)/1000,
    ltv = as.numeric(loan_amount)/property_value*100) %>%                
  filter( !is.na(debt_to_income_ratio) &
    !is.na(ltv) & 
    ltv <= 150 & 
    !income < 0 ) %>%
  mutate( debt_to_income_ratio = ifelse(debt_to_income_ratio %in% c(20,25,33,55,60),
         jitter(debt_to_income_ratio, amount = 3), jitter(debt_to_income_ratio))) %>%
  select(-lei, -combined_loan_to_value_ratio, -occupancy_type, -action_taken, -state_code)

# Run summary to analyze data, check for any residual NA values in data. 
summary(lardata)
colSums(is.na(lardata))

###########################################################################
# Exploratory Data Analysis                                               #
###########################################################################

#str(lardata)

# Proportions of Decision class (approval/denials).
prop.table(table(lardata$Decision))*100

# Plot debt_to_income histogram and density with Decision as fill. 
p1 <- ggplot(lardata, aes(x = debt_to_income_ratio, color = Decision, fill = Decision)) +
  geom_histogram(alpha = 0.8, binwidth = 5,position = "dodge") +
  geom_density(aes(y = after_stat(count) *1.0), fill = NA) +
  labs( title = "Debt-to-Income histogram & density" , x = "Debt-to-Income" , y = "Density(Counts)") +
  theme(plot.title = element_text(size =10, color = 'blue'),legend.position = 'bottom')

# Plot ltv histogram and density with Decision as fill. 
p2 <- ggplot(lardata, aes(x = ltv, color = Decision, fill = Decision)) +
  geom_histogram(alpha = 0.8, binwidth = 10,position = "dodge") +
  geom_density(aes( y = after_stat(count) *1.0), fill = NA) +
  labs( title = "LTV (Loan to Value) histogram & density" , x = "LTV" , y = "Density(Counts)") +
  theme(plot.title = element_text(size =10, color = 'blue'),legend.position = 'bottom')

grid.arrange(p1,p2,ncol = 2)

# Plot income histogram and density with Decision as fill. 
p3 <- ggplot(lardata, aes(x = income, color = Decision, fill = Decision)) +
  geom_histogram(alpha = 0.5, binwidth = 10,position = "dodge") +
  geom_density(aes( y = after_stat(count) * 10.0), fill = NA) +
  xlim(0,1000) +
  labs( title = "Income" , x = "Income" , y = "Density(Counts)") +
  theme(plot.title = element_text(size =10, color = 'blue'),legend.position = 'bottom')

# Plot loan_type (4 categories) with average DTI and average LTV values.
p4 <- lardata %>%
  group_by(loan_type) %>%
  summarize (Counts = trunc(n()/1000), AvgDTI = mean(debt_to_income_ratio), AvgLTV = mean(ltv)) %>%
  pivot_longer(cols = c('AvgDTI','AvgLTV'),names_to = "variable", values_to = "value") %>% 
  ggplot(aes(x = loan_type, y = value, color = variable, fill = variable)) +
  geom_text(aes(label = Counts), color = 'black') +    
  geom_bar(alpha = 0.7, stat = "identity", position = "dodge") +
  labs( title = "DTI/LTV and Counts for Loan Types" , x = "Loan Type" , y = "DTI / LTV (Counts in 000s)") +
  theme(plot.title = element_text(size =10, color = 'blue'),legend.position = 'bottom')

grid.arrange(p3,p4,ncol = 2)

# Slice reference data for intensive process
lardata_sample <- lardata |> slice_sample(n = 100000)

# Scatter Plot of debt_to_income_ratio vs ltv/ color by decision.
p5 <- lardata_sample %>% ggplot(aes(debt_to_income_ratio, ltv, col = Decision)) + 
  geom_point() +
  labs( title = "Debt-to-Income vs LTV" , x = "Debt-to-Income" , y = "LTV") +
  theme(plot.title = element_text(size =10, color = 'blue'),legend.position = 'bottom')

# Scatter Plot of income vs LTV / color by decision.
p6 <- lardata_sample %>% ggplot(aes(income,loan_amount, col = Decision)) + 
  geom_point() + 
  scale_x_continuous(trans= 'log10',limits = c(1,10000)) +
  scale_y_continuous(trans= 'log10',limits = c(1,10000)) +
  labs( title = "Income vs Loan Amount" , x = "Income (in 000s)" , y = "Loan Amount (in 000s)") +
  theme(plot.title = element_text(size =10, color = 'blue'),legend.position = 'bottom')

grid.arrange(p5,p6,ncol = 2)

# Boxplot of DTI vs Decision.
p7 <- lardata_sample %>% ggplot(aes(x = Decision, y = debt_to_income_ratio)) +
  geom_boxplot () +
  stat_summary( fun = "mean", geom = "text", aes(label = after_stat(round(y,2)))) +
  labs( title = "DTI Boxplot" , x = "Decision" , y = "Debt to Income Ratio") +
  theme(plot.title = element_text(size =10, color = 'blue'),legend.position = 'bottom')

p7

# Measure Correlation between Decision and other variables.
lardata %>%
  select(Decision, ltv, debt_to_income_ratio, property_value,income, loan_type) %>%
  mutate(Decision = as.numeric(Decision)) %>%
  cor(., use = "complete.obs")


###################################################################
# Create HOLD out data set. Create train and test data set        #
###################################################################

## Separate out Final holdout data set. 
set.seed(1, sample.kind ="Rounding")
hold_index <- createDataPartition(y = lardata$Decision, times =1 , p = 0.2, list = FALSE)
refdata <- lardata[-hold_index,]
holdout <- lardata[hold_index,]

## Create training and test data set from reference data set. 
test_index <- createDataPartition(y = refdata$Decision, times = 1 , p = 0.2, list = FALSE)
traindata  <- refdata[-test_index,]
testdata   <- refdata[test_index,]

###################################################################
# Build model                                                     #
###################################################################

# Set benchmark / guessing the Decision
y_hat <- as.factor(sample(c('1','0'), nrow(testdata), replace = TRUE))
guess <- confusionMatrix(y_hat,testdata$Decision)

# Capture results in results data.tibble.
results <- data_frame( method = "Just Guess", 
                       accuracy = guess$overall['Accuracy'], 
                       specificity = guess$byClass['Specificity'],
                       sensitivity = guess$byClass['Sensitivity'])

# Set benchmark / educated guess and run confusion matrix.
p <- mean(traindata$Decision == 1)
y_hat <- as.factor(sample(c('1','0'), nrow(testdata), replace = TRUE, prob = c(p,1-p)))
informedguess <- confusionMatrix(y_hat,testdata$Decision)

# Capture results in results data.tibble.
results <- bind_rows(results, data_frame( method = "Informed Guess", 
                       accuracy = informedguess$overall['Accuracy'], 
                       specificity = informedguess$byClass['Specificity'],
                       sensitivity = informedguess$byClass['Sensitivity']))


# Run/Fit Glm linear model, predict and run confusion matrix 
glmfit <- traindata %>% glm(formula = Decision ~ debt_to_income_ratio + income + property_value + ltv + loan_type, family = 'binomial')
p_hat <- predict(glmfit,testdata,type = "response")
glm_y_hat <- as.factor(ifelse(p_hat > 0.5,1,0))
glmpred <- confusionMatrix(glm_y_hat,testdata$Decision)

# Capture results in results data.tibble.
results <- bind_rows(results, data_frame( method = "Glm Prediction", 
                         accuracy = glmpred$overall['Accuracy'], 
                         specificity = glmpred$byClass['Specificity'],
                         sensitivity = glmpred$byClass['Sensitivity']))

# Sample and create short data set for KNN and RF models.
traindata_short <- traindata |> slice_sample(n = 100000)

# Run/Fit Knn model, using three variables, predict and run confusion matrix.
# KNN was iterated with K = 1 - 35 all odd numbers and finally k=33 was selected.
knnfit <- train(Decision ~ debt_to_income_ratio + income + property_value, 
                data = traindata_short,
                method = "knn", 
                preProcess = c("center", "scale","medianImpute"),
                tuneGrid = expand.grid(k = c(29,33)))

knn_y_hat <- predict(knnfit,testdata, type = "raw")
knnpred <- confusionMatrix(knn_y_hat,testdata$Decision)

# Capture results in results data.tibble.
results <- bind_rows(results, data_frame( method = "Knn Prediction", 
                                          accuracy = knnpred$overall['Accuracy'], 
                                          specificity = knnpred$byClass['Specificity'],
                                          sensitivity = knnpred$byClass['Sensitivity']))

# Run/Fit Random/Forest model, using three variables, predict and run confusion matrix.
rffit <- train(Decision ~ debt_to_income_ratio + income + property_value,
               data = traindata_short,
               method = "rf",
               ntree = 200,
               nodesize = 5,
               preProcess = c('medianImpute'))

rf_y_hat <- predict(rffit, testdata)
rfpred <- confusionMatrix(rf_y_hat,testdata$Decision)

# Capture results in results data.tibble.
results <- bind_rows(results, data_frame( method = "Random Forest Prediction", 
                                          accuracy = rfpred$overall['Accuracy'], 
                                          specificity = rfpred$byClass['Specificity'],
                                          sensitivity = rfpred$byClass['Sensitivity']))

###################################################################
# Publish results / select RF as final model                       #
###################################################################

# Assess Final model 
final_y_hat <- predict(rffit, holdout)
finalpred <- confusionMatrix(final_y_hat,holdout$Decision)
results <- bind_rows(results, data_frame( method = "Final (RF) Prediction", 
                                          accuracy = finalpred$overall['Accuracy'], 
                                          specificity = finalpred$byClass['Specificity'],
                                          sensitivity = finalpred$byClass['Sensitivity']))

#Publish results
results
