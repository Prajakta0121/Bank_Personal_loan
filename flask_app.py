from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("bank_loan_model.pkl", "rb"))

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'GET':
        return render_template("bank_p_loan.html")

    if request.method == 'POST':

        age = int(request.form["age"])
        income = int(request.form["income"])
        ex_year = int(request.form["ex_year"])
        fam_member = int(request.form["fam_member"])
        avg = int(request.form["avg"])

        pred = model.predict([[age, income, ex_year, fam_member,avg]])

        result = "Loan Approved" if pred[0] == 1 else "Loan Not Approved"

        return render_template("predic_result.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
