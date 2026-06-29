import customtkinter as ctk
from genetic_algorithm_app import GeneticAlgorithmApp

if __name__ == "__main__":
    root = ctk.CTk()
    app = GeneticAlgorithmApp(root)
    root.mainloop()