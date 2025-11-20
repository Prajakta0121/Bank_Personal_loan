# 1. Import Necessary Libraries
import pandas as pd
import pickle
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# 2. Load and Prepare the Data
df = pd.read_csv('bank_personal_loan.csv')

# 3. Use LabelEncoder to Convert Categorical Variables
le = LabelEncoder()
categorical_columns = ['Age', 'Income', 'Experience', 'Family']
for col in categorical_columns:
    df[col] = le.fit_transform(df[col])

# 4. Define Features
X = df[[ 'Age', 'Income', 'Experience', 'Family', 'CCAvg']]

y = df['PersonalLoan']     # Approved = 1, Not Approved = 0

# 6. Initialize Decision Tree Classifier
dtc_model = DecisionTreeClassifier(random_state=65)

# 7. Train the Model
dtc_model.fit(X, y)

# 8. Predict Loan Approval
#pred = dtc_model.predict([[1, 30, 55000, 8000, 24, 720, 2, 1]])
#print(pred)

# 9. Save the Trained Model
model_file = open('bank_loan_model.pkl', 'wb')
pickle.dump(dtc_model, model_file)
model_file.close()
