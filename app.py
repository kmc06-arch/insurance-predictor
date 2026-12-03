# app.py - Insurance cost helper (CLI)
import joblib
import pandas as pd

model = joblib.load("insurance_model.joblib")
AVERAGE_CHARGE = 13270  # dataset mean charge (USD/year)


def ask_user():
    """Ask the user for their information and return it as a DataFrame row."""
    age = int(input("Age: "))
    sex = input("Sex (male/female): ").strip().lower()
    bmi = float(input("BMI: "))
    children = int(input("Number of children: "))
    smoker = input("Smoker? (yes/no): ").strip().lower()
    region = input("Region (northeast/northwest/southeast/southwest): ").strip().lower()
    return pd.DataFrame([{"age": age, "sex": sex, "bmi": bmi, "children": children,
                          "smoker": smoker, "region": region}])


def predict(person):
    return float(model.predict(person)[0])


# Feature A: predict yearly insurance cost
def feature_yearly_cost():
    person = ask_user()
    cost = predict(person)
    print(f"\nPredicted yearly insurance cost: ${cost:,.0f}")
    diff = cost - AVERAGE_CHARGE
    word = "above" if diff > 0 else "below"
    print(f"That is ${abs(diff):,.0f} {word} the average (${AVERAGE_CHARGE:,}).")


def main():
    while True:
        print("\n=== Insurance Cost Helper ===")
        print("1. Predict my yearly insurance cost")
        print("0. Exit")
        choice = input("Choose: ").strip()
        if choice == "1":
            feature_yearly_cost()
        elif choice == "0":
            print("Goodbye!")
            break
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()