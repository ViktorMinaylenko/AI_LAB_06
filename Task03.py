import pandas as pd

data = [
    ["Sunny", "Hot", "High", "Weak", "No"],
    ["Sunny", "Hot", "High", "Strong", "No"],
    ["Overcast", "Hot", "High", "Weak", "Yes"],
    ["Rain", "Mild", "High", "Weak", "Yes"],
    ["Rain", "Cool", "Normal", "Weak", "Yes"],
    ["Rain", "Cool", "Normal", "Strong", "No"],
    ["Overcast", "Cool", "Normal", "Strong", "Yes"],
    ["Sunny", "Mild", "High", "Weak", "No"],
    ["Sunny", "Cool", "Normal", "Weak", "Yes"],
    ["Rain", "Mild", "Normal", "Weak", "Yes"],
    ["Sunny", "Mild", "Normal", "Strong", "Yes"],
    ["Overcast", "Mild", "High", "Strong", "Yes"],
    ["Overcast", "Hot", "Normal", "Weak", "Yes"],
    ["Rain", "Mild", "High", "Strong", "No"],
]

df = pd.DataFrame(data, columns=["Outlook", "Temperature", "Humidity", "Wind", "Play"])

p_yes = (df["Play"] == "Yes").mean()
p_no = 1 - p_yes

def conditional_prob(feature, value, play_value):
    freq = pd.crosstab(df[feature], df["Play"])
    if value not in freq.index:
        return 1e-6
    numerator = freq.loc[value, play_value]
    denominator = freq[play_value].sum()
    return numerator / denominator

new_sample = {
    "Outlook": "Overcast",
    "Humidity": "High",
    "Wind": "Strong"
}

p_x_yes = (
    conditional_prob("Outlook", new_sample["Outlook"], "Yes") *
    conditional_prob("Humidity", new_sample["Humidity"], "Yes") *
    conditional_prob("Wind", new_sample["Wind"], "Yes") *
    p_yes
)

p_x_no = (
    conditional_prob("Outlook", new_sample["Outlook"], "No") *
    conditional_prob("Humidity", new_sample["Humidity"], "No") *
    conditional_prob("Wind", new_sample["Wind"], "No") *
    p_no
)

print(f"P(X|Yes)*P(Yes) = {p_x_yes:.6f}")
print(f"P(X|No)*P(No) = {p_x_no:.6f}")

if p_x_yes > p_x_no:
    print("\n Висновок: Матч ВІДБУДЕТЬСЯ (Yes)")
else:
    print("\n Висновок: Матч НЕ ВІДБУДЕТЬСЯ (No)")
