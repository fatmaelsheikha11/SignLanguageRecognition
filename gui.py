import os
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk, ImageOps

from preprocess import preprocess
from segmentation import segment_hand
from features import shape_features, FEATURE_NAMES
from contour_features import contour_texture_features

HERE = os.path.dirname(os.path.abspath(__file__))

BG, SIDE, CARD = "#140F1F", "#1D1530", "#291D42"
PINK, PINK_HOVER, TEXT, MUTED = "#DB2777", "#BE185D", "#FFFFFF", "#B4A7CC"

STAGES = [
    ("1. Preprocessing", "Crop borders, resize to 200x200, Gaussian blur, sharpening, gamma for dark images."),
    ("2. Segmentation", "Median blur, lighting check, multi-Otsu (GrabCut if front-lit), opening and closing, "
                        "largest component, hole filling, wrist crop."),
    ("3. Shape features (23)", "Area, convex hull, solidity, holes, skeleton endpoints, moments."),
    ("4. Contour and texture features (160)", "Chain code histograms, GLCM, finger features, gradient orientation grid."),
    ("5. Classification", "StandardScaler + SVM predicts one of 24 letters (J and Z need motion)."),
]


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Sign Language Recognition System")
        self.geometry("1200x750")
        self.minsize(1000, 650)
        self.configure(fg_color=BG)

        self.image = None
        self.results_cache = None
        path = os.path.join(HERE, "model.joblib")
        self.model = joblib.load(path) if os.path.exists(path) else None

        side = ctk.CTkFrame(self, width=220, fg_color=SIDE, corner_radius=15)
        side.pack(side="left", fill="y", padx=(15, 5), pady=15)
        side.pack_propagate(False)
        ctk.CTkLabel(side, text="SIGN LANGUAGE\nRECOGNITION", font=("Arial", 20, "bold"),
                     text_color=TEXT).pack(pady=(35, 50))
        ctk.CTkLabel(side, text="Computer Vision Project", font=("Arial", 11),
                     text_color=MUTED).pack(side="bottom", pady=25)

        area = ctk.CTkFrame(self, fg_color="transparent")
        area.pack(side="left", fill="both", expand=True, padx=20, pady=20)
        area.grid_rowconfigure(0, weight=1)
        area.grid_columnconfigure(0, weight=1)

        self.pages = {}
        for name in ("Home", "Recognition", "Results", "Pipeline", "About"):
            page = ctk.CTkFrame(area, fg_color="transparent")
            page.grid(row=0, column=0, sticky="nsew")
            self.pages[name] = page
            ctk.CTkButton(side, text=name, command=lambda n=name: self.show(n), height=45, corner_radius=10,
                          fg_color="transparent", hover_color="#3D2B5E", text_color=TEXT,
                          font=("Arial", 14)).pack(fill="x", padx=15, pady=7)

        self.build_home(self.pages["Home"])
        self.build_about(self.pages["About"])
        self.build_recognition(self.pages["Recognition"])
        self.build_results(self.pages["Results"])
        self.build_pipeline(self.pages["Pipeline"])
        self.show("Home")

    def button(self, parent, text, command):
        return ctk.CTkButton(parent, text=text, command=command, height=40,
                             fg_color=PINK, hover_color=PINK_HOVER, font=("Arial", 14, "bold"))

    def title_label(self, parent, text):
        ctk.CTkLabel(parent, text=text, font=("Arial", 24, "bold"),
                     text_color=TEXT).pack(anchor="w", pady=(0, 12))

    def show(self, name):
        self.pages[name].tkraise()
        if name == "Results" and self.results_cache is None:
            self.after(50, self.load_results)


    def build_home(self, page):
        ctk.CTkLabel(page, text="Welcome to Sign Language Recognition", font=("Arial", 30, "bold"),
                     text_color=TEXT).pack(pady=(100, 25))
        ctk.CTkLabel(page, text="An interactive system for recognizing hand signs using Computer Vision.",
                     font=("Arial", 16), text_color=MUTED).pack(pady=10)
        self.button(page, "Start Recognition", lambda: self.show("Recognition")).pack(pady=35)

    def build_about(self, page):
        ctk.CTkLabel(page, text="About The Project", font=("Arial", 30, "bold"),
                     text_color=TEXT).pack(pady=(80, 30))
        ctk.CTkLabel(page, font=("Arial", 17), text_color="#E4DCF2", text=(
            "Sign Language Recognition System\n\n"
            "This project aims to recognize hand signs using Computer Vision and Machine Learning.\n\n"
            "The system includes image preprocessing, hand segmentation,\n"
            "feature extraction, and classification.")).pack(pady=20)


    def build_recognition(self, page):
        self.title_label(page, "Recognize a sign")
        grid = ctk.CTkFrame(page, fg_color="transparent")
        grid.pack(fill="both", expand=True)

        titles = ["Original image", "Preprocessed image", "Hand mask", "Contour and convex hull"]
        self.views = []
        for i, title in enumerate(titles):
            row, col = 0, i
            grid.grid_rowconfigure(row, weight=1, uniform="r")
            grid.grid_columnconfigure(col, weight=1, uniform="c")
            card = ctk.CTkFrame(grid, fg_color=CARD, corner_radius=12)
            card.grid(row=row, column=col, sticky="nsew", padx=6, pady=6)
            ctk.CTkLabel(card, text=title, font=("Arial", 14, "bold"), text_color=TEXT, wraplength=180).pack(pady=12)
            holder = tk.Frame(card, bg=CARD, width=150, height=250)
            holder.pack(fill="both", expand=True, padx=8, pady=8)
            label = tk.Label(holder, bg=CARD, fg=MUTED, text="No image yet")
            label.place(relwidth=1, relheight=1)
            self.views.append(label)

        self.info = ctk.CTkLabel(page, text="Green = contour, pink = convex hull",
                                 text_color=MUTED, font=("Arial", 13))
        self.info.pack(pady=(8, 0))
        self.result = ctk.CTkLabel(page, text="Load an image to start", text_color="#F9A8D4",
                                   font=("Arial", 24, "bold"))
        self.result.pack()
        buttons = ctk.CTkFrame(page, fg_color="transparent")
        buttons.pack(pady=(8, 0))
        self.button(buttons, "Load Image", self.load_image).pack(side="left", padx=8)
        self.button(buttons, "Recognize Sign", self.recognize).pack(side="left", padx=8)

    def display(self, index, bgr):
        label = self.views[index]
        self.update_idletasks()
        size = (max(label.winfo_width() - 4, 150), max(label.winfo_height() - 4, 100))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(ImageOps.contain(Image.fromarray(rgb), size))
        label.configure(image=photo, text="")
        label.image = photo

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)  # works with Arabic paths
        if image is None or min(image.shape[:2]) < 30:
            messagebox.showerror("Cannot open image", "Choose another JPG or PNG image.")
            return
        self.image = image
        for label in self.views[1:]:
            label.configure(image="", text="Press Recognize Sign")
            label.image = None
        self.display(0, image)
        self.result.configure(text="Image loaded")
        self.info.configure(text="Green = contour, pink = convex hull")

    def recognize(self):
        if self.image is None:
            messagebox.showinfo("No image", "Load an image first.")
            return
        try:
            processed = preprocess(self.image)
            mask = segment_hand(processed)
            self.display(1, processed)
            self.display(2, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                self.views[3].configure(image="", text="No hand found")
                self.views[3].image = None
                self.info.configure(text="")
                self.result.configure(text="No hand found, try a clearer image")
                return
            hand = max(contours, key=cv2.contourArea)
            overlay = processed.copy()
            cv2.drawContours(overlay, [hand], -1, (0, 255, 0), 2)
            cv2.drawContours(overlay, [cv2.convexHull(hand)], -1, (180, 0, 255), 2)
            self.display(3, overlay)

            gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
            shape = shape_features(mask)
            x = np.hstack([shape, contour_texture_features(mask, gray)]).reshape(1, -1)
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            solidity = shape[FEATURE_NAMES.index("solidity")]
            info = f"Solidity: {solidity:.2f}   (green = contour, pink = hull)"

            if self.model is None:
                self.info.configure(text=info)
                self.result.configure(text="model.joblib not found next to gui.py")
                return

            letter = self.model.predict(x)[0]
            scores = self.model.decision_function(x)[0]
            ranked = [self.model.classes_[i] for i in np.argsort(scores)[::-1]]
            others = [c for c in ranked if c != letter][:2]
            self.info.configure(text=f"{info}\nTop 3 (ranking, not confidence): "
                                     f"{letter}, {others[0]}, {others[1]}")
            self.result.configure(text=f"Predicted letter: {letter}")
        except Exception as error:
            messagebox.showerror("Recognition failed", str(error))

    # ---------------- Results page ----------------
    def build_results(self, page):
        self.title_label(page, "Test results")
        self.summary = ctk.CTkLabel(page, text="Calculating...", text_color=MUTED,
                                    font=("Arial", 14), justify="left")
        self.summary.pack(anchor="w")
        self.canvas = tk.Canvas(page, bg=CARD, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, pady=10)
        self.canvas.bind("<Configure>", lambda e: self.draw_matrix())

    def load_results(self):
        if self.results_cache is not None:
            return
        if self.model is None:
            self.summary.configure(text="model.joblib not found next to gui.py")
            return
        try:
            a = np.load(os.path.join(HERE, "shape_features.npz"))
            b = np.load(os.path.join(HERE, "contour_features.npz"))
            x = np.nan_to_num(np.hstack([a["X_test"], b["X_test"]]), nan=0.0, posinf=0.0, neginf=0.0)
            y = a["y_test"]
            predicted = self.model.predict(x)
        except Exception as error:
            self.summary.configure(text=f"Could not load the test features: {error}")
            return
        letters = sorted(set(y))
        index = {c: i for i, c in enumerate(letters)}
        matrix = np.zeros((len(letters), len(letters)), int)
        for true, pred in zip(y, predicted):
            matrix[index[true], index[pred]] += 1
        wrong = sorted(((matrix[i, j], t, p) for i, t in enumerate(letters)
                        for j, p in enumerate(letters) if i != j and matrix[i, j]), reverse=True)[:5]
        pairs = ",  ".join(f"{t} as {p} ({n})" for n, t, p in wrong)
        accuracy = np.mean(predicted == y) * 100
        self.summary.configure(text=f"Test accuracy: {accuracy:.2f}% on {len(y)} images\n"
                                    f"Most confused (true as predicted): {pairs}\n"
                                    f"Rows = true letter, columns = predicted letter")
        self.results_cache = (letters, matrix)
        self.draw_matrix()

    def draw_matrix(self):
        if self.results_cache is None:
            return
        letters, matrix = self.results_cache
        c = self.canvas
        c.delete("all")
        cell = min(c.winfo_width(), c.winfo_height()) / (len(letters) + 2)
        left = (c.winfo_width() - cell * len(letters)) / 2
        top = cell * 1.5
        font = ("Arial", max(int(cell * 0.35), 8), "bold")
        low, high = np.array([47, 29, 71]), np.array([219, 39, 119])
        for i, letter in enumerate(letters):
            middle = (i + 0.5) * cell
            c.create_text(left + middle, top - cell / 2, text=letter, fill=TEXT, font=font)
            c.create_text(left - cell / 2, top + middle, text=letter, fill=TEXT, font=font)
            total = max(matrix[i].sum(), 1)
            for j, count in enumerate(matrix[i]):
                color = low + (high - low) * np.sqrt(count / total)
                x, y = left + j * cell, top + i * cell
                c.create_rectangle(x, y, x + cell, y + cell, outline=BG,
                                   fill="#%02x%02x%02x" % tuple(color.astype(int)))
                if count:
                    c.create_text(x + cell / 2, y + cell / 2, text=str(count), fill=TEXT, font=font)


    def build_pipeline(self, page):
        self.title_label(page, "Project pipeline")
        for title, text in STAGES:
            card = ctk.CTkFrame(page, fg_color=CARD, corner_radius=12)
            card.pack(fill="x", pady=6)
            ctk.CTkLabel(card, text=title, font=("Arial", 16, "bold"),
                         text_color=TEXT).pack(anchor="w", padx=16, pady=(10, 0))
            ctk.CTkLabel(card, text=text, text_color=MUTED, font=("Arial", 13), justify="left",
                         wraplength=700).pack(anchor="w", padx=16, pady=(0, 10))


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    App().mainloop()
