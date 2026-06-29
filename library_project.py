import tkinter as tk
from tkinter import ttk
import customtkinter as ctk
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.model_selection import train_test_split
from deap import base, creator, tools
import random
import time
from datetime import datetime
import copy
import threading
from ga_operators import GAOperators
from mlp_evaluator import MLPEvaluator
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from knn_evaluator import KNNEvaluator
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas.api.types as pd_types
from kmeans_evaluator import KMeansEvaluator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import tensorflow as tf