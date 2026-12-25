import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
df = pd.read_csv(r"C:\Users\yashw\Downloads\customer_churn.csv.csv")

print(df.head())
df.info()
print(df.describe())
print(df.shape)
print(df.columns)
#check missing values
print(df.isnull().sum())
#check for duplicates
print(df.duplicated().sum())
#remove duplicates
df=df.drop_duplicates()
#checking the dataset again after removing duplicates
print(df.shape)
print(df.isnull().sum())
#Exploratory Data Analysis understanding teh data using visualizations
#howmany customers are leaving
print(df["Churn"].value_counts())
#how many customers are staying
#which customers are leaving and which are staying
#yes means the customer left
#no means the custtomer stayed


#caluclate the percentage of customers who left and stayed
print(df["Churn"].value_counts(normalize=True)*100)
#create a bar chart to visualize the churn rate
df["Churn"].value_counts().plot(kind="bar")
plt.title("customer churn distribution")
plt.xlabel("Churn")
plt.ylabel("Number of customers")
plt.show()
#customer tenure anaysis-> tenure means the nu of months a customer has stayed with in the company

print(df.groupby("Churn")["tenure"].mean())
df.boxplot(column="tenure",by="Churn")
plt.title("Customer tenure vs churn")
plt.xlabel("Churn")
plt.ylabel("Tenure")
plt.show()
#monthly charge anaysis
print(df.groupby("Churn")["MonthlyCharges"].mean())
df.boxplot(column="MonthlyCharges",by="Churn")
plt.title("Monthly Charges vs Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.show()
#contract analysis->we compare different contract types to understand customer churn
print(pd.crosstab(df["Contract"],df["Churn"]))
#cross tab means ->compare two columns and counts their combination
pd.crosstab(df["Contract"],df["Churn"]).plot(kind="bar")
plt.title("Contract type vs Churn") 
plt.xlabel("Contract type")
plt.ylabel("Number of customers")   
plt.show()
# Convert Churn into numerical values
df["Churn_num"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Select numerical columns
numeric_df = df.select_dtypes(include=["number"])

# Calculate correlation
correlation = numeric_df.corr()

print(correlation)

# Visualize correlation
plt.figure(figsize=(10, 7))
plt.imshow(correlation, cmap="coolwarm")
plt.colorbar()

plt.xticks(range(len(correlation.columns)),
           correlation.columns, rotation=45)

plt.yticks(range(len(correlation.columns)),
           correlation.columns)

plt.title("Customer Churn Correlation Heatmap")
plt.tight_layout()
plt.show()
print(df.info())
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)
print(df["TotalCharges"].dtype)

print(df["TotalCharges"].isnull().sum())
print(df.isnull().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)
print(df.isnull().sum())
df = df.drop("customerID", axis=1)
print(df.shape)
print(df.columns)
#encoding categorical columns
#encoding means converting text values into numbers
categorical_columns=df.select_dtypes(include=["str","object"]).columns
print(categorical_columns)
#encoding the gender column
df["gender"] = df["gender"].map({
    "Female": 0,
    "Male": 1
})  
print(df["gender"].value_counts())
print(df["gender"].head())
binary_columns = ["Partner", "Dependents", "PhoneService", "PaperlessBilling","Churn"]
for col in binary_columns:
    df[col] = df[col].map({
        "Yes": 1,
        "No": 0
    })
    print(df[binary_columns].head())

df = df.drop("Churn_num", axis=1)
print(df.head())
print(df.dtypes)
print(df.isnull().sum())
# One-Hot Encoding

categorical_columns = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod"
]

df = pd.get_dummies(
    df,
    columns=categorical_columns,
    drop_first=True,
    dtype=int
)

print(df.head())
print(df.dtypes)
print(df.shape)
# Separate input features and target

X = df.drop("Churn", axis=1)

y = df["Churn"]

# Check shapes
print("X shape:", X.shape)
print("y shape:", y.shape)

print(X.head())
print(y.head())
#train test split
#Variable	Meaning
#X_train->Input data for training
#X_test->Input data for testing
#y_train->Correct answers for training
#y_test->Correct answers for testing
X_train,X_test,y_train,y_test=train_test_split(
    X, y,  #X contains 30 customer features.
             #y contains the Churn column
    test_size=0.2,#this tells python to keep 20% of the dataset for testing
     random_state=42, #this makes the random split repetable
     stratify=y #this maintains the proportion of bothh classes (0 and 1) in the taraing and testing data

)
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
#feature scalling->Feature Scaling brings numerical features onto a comparable scale so that Logistic Regression can learn more effectively.

scaler=StandardScaler()#-> create a tool that standardizes numerical features
X_train_scaled=scaler.fit_transform(X_train)#   ->fit ()-> calculate the mean and standard deviation from tarining data
X_test_scaled=scaler.transform(X_test)#-> uses those values to scale the tarining dataq
print("Before scaling:")
print(X_train.head())

print("After scaling:")
print(X_train_scaled[:5])

print("Scaled training shape:", X_train_scaled.shape)
print("Scaled testing shape:", X_test_scaled.shape)
#Model Training using Logistic Regression.
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)
#model = Variable where we store our ML model.
#LogisticRegression() = Creates the algorithm.
# max_iter=1000 = Allows the algorithm up to 1,000 iterations to find suitable model


#Train the model 
model.fit(X_train_scaled,y_train)
#X_train_scaled → Customer information.
#y_train → Actual churn answers.
print("Model training completed!")
#Making Predictions.
#Prediction means asking our trained model to give an answer using new input data.
#In your project:
#0 = Customer stays.
#1 = Customer leaves.
y_pred = model.predict(X_test_scaled)
#model = Your trained Logistic Regression model.
#.predict() = Function that makes predictions.
#X_test_scaled = Testing customer information.
#y_pred = Stores the predicted answers.
# Display predictions
print("Predicted values:")
print(y_pred[:10])

# Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")
#- y_test = Actual answers.
#- y_pred = Model predictions.
#- accuracy_score() = Compares actual and predicted answers.
#- accuracy = Stores the calculated accuracy.
#CONFUSION MATRIX
#Confusion Matrix is used to evaluate classification models, such as Logistic Regression, Random Forest and Decision Trees.
# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)
#Precision – How many predictions were correct?
#Recall – How many actual customers did we find?
#F1-score – Balance between Precision and Recall
# Calculate precision, recall and f1-score

print("Classification Report:")

print(classification_report(y_test, y_pred))
#Random Forest Classifier.
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
#- n_estimators=200: Creates 200 decision trees.
#- random_state=42: Keeps results reproducible.
rf_model.fit(X_train, y_train)
print("Random Forest training completed!")
#- X_train = training input data.
#- y_train = actual churn answers.
#" I used Random Forest because it combines multiple decision trees and uses majority voting to make predictions. It can capture complex patterns in customer data. I compared it with Logistic Regression to identify which model performs better."
#predictions using Random Forest.
rf_pred = rf_model.predict(X_test)
print("Random Forest Predictions:")
print(rf_pred[:10])
#- X_test → New customer data the model hasn't seen during training.
#- predict() → Predicts whether each customer will leave.
#- rf_pred → Stores the predictions.
#- 0 → Customer stays.
#- 1 → Customer leaves.
#Random Forest Accuracy.
rf_accuracy = accuracy_score(y_test, rf_pred)

print("Random Forest Accuracy:", rf_accuracy * 100, "%")
#- y_test → Actual customer results.
#- rf_pred → Random Forest predictions.
#- accuracy_score() → Compares actual results with predicted results.
#- rf_accuracy → Stores the accuracy.
rf_accuracy = accuracy_score(y_test, rf_pred)
print("Logistic Regression:", accuracy * 100, "%")
print("Random Forest:", rf_accuracy * 100, "%")
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train_scaled, y_train)
# Train
model.fit(X_train_scaled, y_train)

# Predict
y_pred = model.predict(X_test_scaled)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred) * 100)

# Confusion Matrix
print(confusion_matrix(y_test, y_pred))

# Classification Report
print(classification_report(y_test, y_pred))
importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.head(10))
joblib.dump(rf_model, "churn_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Models saved successfully!")
joblib.dump(X.columns.tolist(), "columns.pkl")

print("Columns saved successfully!")