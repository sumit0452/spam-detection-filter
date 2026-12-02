"""Simple window app for the spam filter. Run by double-clicking run_app.bat (Windows)."""
import tkinter as tk
from tkinter import messagebox

import joblib

import spam_filter as sf


def get_model():
    """Load the saved model; train a new one if it is missing or unreadable."""
    try:
        if sf.MODEL_PATH.exists():
            return joblib.load(sf.MODEL_PATH)
    except Exception:
        pass  # e.g. library version mismatch -> retrain below
    sf.train()
    return joblib.load(sf.MODEL_PATH)


class App:
    def __init__(self, root, model):
        self.model = model
        root.title("Spam Detection Filter")
        root.geometry("560x380")
        root.configure(padx=15, pady=15)

        tk.Label(root, text="Type or paste a message:",
                 font=("Arial", 12)).pack(anchor="w")
        self.box = tk.Text(root, height=8, font=("Arial", 12), wrap="word")
        self.box.pack(fill="x", pady=8)

        row = tk.Frame(root)
        row.pack(anchor="w")
        tk.Button(row, text="Check Message", font=("Arial", 12), command=self.check,
                  bg="#2563eb", fg="white", padx=10).pack(side="left")
        tk.Button(row, text="Clear", font=("Arial", 12),
                  command=self.clear, padx=10).pack(side="left", padx=8)

        self.result = tk.Label(root, text="", font=("Arial", 18, "bold"))
        self.result.pack(pady=(20, 4))
        self.prob = tk.Label(root, text="", font=("Arial", 12))
        self.prob.pack()

    def check(self):
        msg = self.box.get("1.0", "end").strip()
        if not msg:
            messagebox.showinfo("Empty", "Please type a message first.")
            return
        label, p = sf.classify(self.model, msg)
        is_spam = label == "SPAM"
        self.result.config(text=label, fg="#dc2626" if is_spam else "#16a34a")
        self.prob.config(text=f"Spam probability: {p:.2%}")

    def clear(self):
        self.box.delete("1.0", "end")
        self.result.config(text="")
        self.prob.config(text="")


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    model = get_model()
    root.deiconify()
    App(root, model)
    root.mainloop()
