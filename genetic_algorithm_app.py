from library_project import *

class GeneticAlgorithmApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Генетический алгоритм для MLP")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")
        self.data = self.best_ind = self.best_train_ind = self.best_test_ind = self.toolbox = None
        self.current_generation = 0
        self.log_text = self.X_train = self.X_test = self.y_train = self.y_test = self.start_time = self.results_file = None
        self.ga_running = False
        self.activation_functions = ['relu', 'elu', 'tanh', 'sigmoid', 'linear']
        self.ga_operators = GAOperators(self)
        self.mlp_evaluator = MLPEvaluator(self)
        self.knn_evaluator = KNNEvaluator(self)
        self.kmeans_evaluator = KMeansEvaluator(self)
        self.default_settings = {
            'min_layers': 1,
            'max_layers': 5,
            'min_neurons': 4,
            'max_neurons': 256,
            'min_epochs': 10,
            'max_epochs': 500,
            'min_lr': 0.0001,
            'max_lr': 0.1,
            'crossover_method': 'cxBlend',
            'mutation_method': 'mutGaussian',
            'selection_method': 'selTournament'
        }

        self.create_widgets()

    def create_widgets(self):
        self.tab_control = ttk.Notebook(self.root)
        self.mlp_tab = ctk.CTkFrame(self.tab_control)
        self.tab_control.add(self.mlp_tab, text='Многослойный перцептрон')
        self.knn_tab = ctk.CTkFrame(self.tab_control)
        self.tab_control.add(self.knn_tab, text='K-ближайших соседей')
        self.kmeans_tab = ctk.CTkFrame(self.tab_control)
        self.tab_control.add(self.kmeans_tab, text='K-средних')
        self.tab_control.pack(expand=1, fill='both')
        self.create_mlp_tab()
        self.create_knn_tab()
        self.create_kmeans_tab()

    def create_mlp_tab(self):
        from mlp_tab import create_mlp_tab
        create_mlp_tab(self)

    def create_knn_tab(self):
        from knn_tab import create_knn_tab
        create_knn_tab(self)

    def create_kmeans_tab(self):
        from kmeans_tab import create_kmeans_tab
        create_kmeans_tab(self)


    def load_csv(self):
        from tkinter import filedialog
        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if file_path:
            self.data = pd.read_csv(file_path)
            self.log("=== ЗАГРУЗКА ДАННЫХ ===")
            self.log(f"Данные загружены из файла: {file_path}")
            self.log(f"Размер данных: {self.data.shape}")
            self.log("")

    def log(self, message):
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.root.update()

    def knn_log(self, message):
        self.knn_log_text.insert(tk.END, message + "\n")
        self.knn_log_text.see(tk.END)
        self.root.update()

    def kmeans_log(self, message):
        self.kmeans_log_text.insert(tk.END, message + "\n")
        self.kmeans_log_text.see(tk.END)
        self.root.update()

    def get_activation_functions(self):
        return [func for func, var in self.activation_vars if var.get() == 1]

    def plot_confusion_matrix(self, cm, frame, title):
        for widget in frame.winfo_children():
            widget.destroy()
        fig, ax = plt.subplots(figsize=(4, 4))
        cax = ax.matshow(cm, cmap=plt.cm.Blues)
        plt.title(title, pad=20)
        plt.xlabel("Предсказанный класс")
        plt.ylabel("Истинный класс")
        fig.colorbar(cax, shrink=0.8)
        for (i, j), val in np.ndenumerate(cm):
            ax.text(j, i, f"{val}", ha='center', va='center',
                    color='red' if val > cm.max() / 2 else 'black',
                    fontsize=12)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self.root.update()

    def log_individual(self, gen, idx, pop_size, individual, metrics_train, metrics_test):
        lr = float(individual[0])
        n_layers = int(individual[1])
        neurons_per_layer = individual[2:2 + n_layers]
        activations_indices = individual[2 + n_layers:2 + 2 * n_layers]
        epochs = int(individual[-1])
        available_activations = self.get_activation_functions()
        self.log(f"\nОсобь {idx + 1}/{pop_size}:")
        self.log("\n=== ОЦЕНКА ОСОБИ ===\n")
        self.log("Гиперпараметры:")
        self.log(f" - Скорость обучения: {lr:.5f}")
        self.log(f" - Количество слоев: {n_layers}")
        self.log(f" - Нейроны в слоях: {neurons_per_layer}")
        self.log(
            f" - Функции активации: {[available_activations[int(i) % len(available_activations)] for i in activations_indices]}")
        self.log(f" - Эпохи обучения: {epochs}\n")
        self.log("МЕТРИКИ НА ОБУЧЕНИИ:")
        self.log(f" - Accuracy: {metrics_train['accuracy']:.4f}")
        self.log(f" - Precision: {metrics_train['precision']:.4f}")
        self.log(f" - Recall: {metrics_train['recall']:.4f}")
        self.log(f" - F1-score: {metrics_train['f1']:.4f}")
        self.log(f"Матрица ошибок (обучение):\n{metrics_train['cm']}\n")
        self.log("МЕТРИКИ НА ТЕСТИРОВАНИИ:")
        self.log(f" - Accuracy: {metrics_test['accuracy']:.4f}")
        self.log(f" - Precision: {metrics_test['precision']:.4f}")
        self.log(f" - Recall: {metrics_test['recall']:.4f}")
        self.log(f" - F1-score: {metrics_test['f1']:.4f}")
        self.log(f"Матрица ошибок (тестирование):\n{metrics_test['cm']}")

    def update_best_individuals(self, best_train_ind, best_test_ind,
                                train_metrics, test_metrics):
        available_activations = self.get_activation_functions()
        lr_train = float(best_train_ind[0])
        n_layers_train = int(best_train_ind[1])
        neurons_train = best_train_ind[2:2 + n_layers_train]
        acts_train = [available_activations[int(i) % len(available_activations)] for i in
                      best_train_ind[2 + n_layers_train:2 + 2 * n_layers_train]]
        epochs_train = int(best_train_ind[-1])
        self.best_train_params.delete("1.0", tk.END)
        self.best_train_params.insert(tk.END, "=== ЛУЧШИЕ ПО ОБУЧЕНИЮ ===\n\n")
        self.best_train_params.insert(tk.END, f" - Скорость обучения: {lr_train:.5f}\n")
        self.best_train_params.insert(tk.END, f" - Количество слоев: {n_layers_train}\n")
        self.best_train_params.insert(tk.END, f" - Нейроны в слоях: {neurons_train}\n")
        self.best_train_params.insert(tk.END, f" - Функции активации: {acts_train}\n")
        self.best_train_params.insert(tk.END, f" - Эпохи обучения: {epochs_train}\n")
        self.best_train_metrics.delete("1.0", tk.END)
        self.best_train_metrics.insert(tk.END, "=== МЕТРИКИ ===\n\n")
        self.best_train_metrics.insert(tk.END, f" - Accuracy: {train_metrics['accuracy']:.4f}\n")
        self.best_train_metrics.insert(tk.END, f" - Precision: {train_metrics['precision']:.4f}\n")
        self.best_train_metrics.insert(tk.END, f" - Recall: {train_metrics['recall']:.4f}\n")
        self.best_train_metrics.insert(tk.END, f" - F1-score: {train_metrics['f1']:.4f}\n")
        lr_test = float(best_test_ind[0])
        n_layers_test = int(best_test_ind[1])
        neurons_test = best_test_ind[2:2 + n_layers_test]
        acts_test = [available_activations[int(i) % len(available_activations)] for i in
                     best_test_ind[2 + n_layers_test:2 + 2 * n_layers_test]]
        epochs_test = int(best_test_ind[-1])
        self.best_test_params.delete("1.0", tk.END)
        self.best_test_params.insert(tk.END, "=== ЛУЧШИЕ ПО ТЕСТИРОВАНИЮ ===\n\n")
        self.best_test_params.insert(tk.END, f" - Скорость обучения: {lr_test:.5f}\n")
        self.best_test_params.insert(tk.END, f" - Количество слоев: {n_layers_test}\n")
        self.best_test_params.insert(tk.END, f" - Нейроны в слоях: {neurons_test}\n")
        self.best_test_params.insert(tk.END, f" - Функции активации: {acts_test}\n")
        self.best_test_params.insert(tk.END, f" - Эпохи обучения: {epochs_test}\n")
        self.best_test_metrics.delete("1.0", tk.END)
        self.best_test_metrics.insert(tk.END, "=== МЕТРИКИ ===\n\n")
        self.best_test_metrics.insert(tk.END, f" - Accuracy: {test_metrics['accuracy']:.4f}\n")
        self.best_test_metrics.insert(tk.END, f" - Precision: {test_metrics['precision']:.4f}\n")
        self.best_test_metrics.insert(tk.END, f" - Recall: {test_metrics['recall']:.4f}\n")
        self.best_test_metrics.insert(tk.END, f" - F1-score: {test_metrics['f1']:.4f}\n")
        self.plot_confusion_matrix(train_metrics['cm'], self.train_cm_frame, "Ошибки (обучение)")
        self.plot_confusion_matrix(test_metrics['cm'], self.test_cm_frame, "Ошибки (тестирование)")

    def init_individual(self, icls):
        return self.ga_operators.init_individual(icls)

    def start_ga(self):
        if self.data is None:
            self.log("Ошибка: данные не загружены!")
            return
        if self.ga_running:
            return
        self.ga_running = True
        self.run_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.start_time = time.time()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_file = f"ga_results_{timestamp}.csv"
        X = self.data.iloc[:, :-1].values
        y = self.data.iloc[:, -1].values
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.log_text.delete("1.0", tk.END)
        self.log("=== ЗАГРУЗКА ДАННЫХ ===")
        self.log(f"Данные загружены. Размеры: X_train={self.X_train.shape}, X_test={self.X_test.shape}")
        self.log("")
        self.log("=== НАЧАЛО ЭВОЛЮЦИИ ===")
        self.log(f"Результаты будут записаны в файл: {self.results_file}")
        self.log(f"Параметры ГА: поколений={self.gen_entry.get()}, особей={self.pop_entry.get()}")
        self.log("")
        creator.create("FitnessTrain", base.Fitness, weights=(1.0,))
        creator.create("FitnessTest", base.Fitness, weights=(1.0,))
        creator.create("IndividualTrain", list, fitness=creator.FitnessTrain)
        creator.create("IndividualTest", list, fitness=creator.FitnessTest)
        toolbox = base.Toolbox()
        toolbox.register("individual_train", lambda icls: self.init_individual(icls), creator.IndividualTrain)
        toolbox.register("individual_test", lambda icls: self.init_individual(icls), creator.IndividualTest)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual_train)
        toolbox.register("clone", copy.deepcopy)

        def evaluate(individual):
            return self.mlp_evaluator.evaluate(individual)

        toolbox.register("evaluate", evaluate)
        self.ga_operators.register_operators(toolbox)
        ngen = int(self.gen_entry.get())
        pop_size = int(self.pop_entry.get())
        pop = toolbox.population(n=pop_size)
        hof_train = tools.HallOfFame(1)
        hof_test = tools.HallOfFame(1)
        stats = tools.Statistics(lambda ind: ind.fitness.values[0])
        stats.register("avg", np.mean)
        stats.register("min", np.min)
        stats.register("max", np.max)
        ga_thread = threading.Thread(
            target=self.run_ga,
            args=(toolbox, pop, hof_train, hof_test, stats, ngen, pop_size)
        )
        ga_thread.daemon = True
        ga_thread.start()

    def stop_ga(self):
        self.ga_running = False
        self.run_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.log("\n=== ЭВОЛЮЦИЯ ПРЕРВАНА ПОЛЬЗОВАТЕЛЕМ ===")

    def run_ga(self, toolbox, pop, hof_train, hof_test, stats, ngen, pop_size):
        try:
            best_train_metrics = None
            best_test_metrics = None
            for gen in range(ngen):
                if not self.ga_running:
                    break
                self.curent_generation = gen + 1
                self.log(f"\n=== ПОКОЛЕНИЕ {self.current_generation}/{ngen} ===")
                self.log("Оценка популяции:\n")
                invalid_ind = [ind for ind in pop if not ind.fitness.valid]
                fitnesses = []
                for idx, ind in enumerate(invalid_ind):
                    if not self.ga_running:
                        break
                    try:
                        ind_train, ind_test = toolbox.evaluate(ind)
                        metrics_train, metrics_test, _ = self.mlp_evaluator.eval_mlp(ind)
                        pop[idx] = ind_train
                        fitnesses.append(ind_train.fitness.values[0])
                        self.log_individual(gen + 1, idx, pop_size, ind, metrics_train, metrics_test)
                        if hof_train.items and ind_train.fitness.values[0] > hof_train.items[0].fitness.values[
                            0] or not hof_train.items:
                            hof_train.update([ind_train])
                            best_train_metrics = metrics_train
                            self.best_train_ind = ind
                        if hof_test.items and ind_test.fitness.values[0] > hof_test.items[0].fitness.values[
                            0] or not hof_test.items:
                            hof_test.update([ind_test])
                            best_test_metrics = metrics_test
                            self.best_test_ind = ind
                        if hof_train.items and hof_test.items and best_train_metrics and best_test_metrics:
                            self.update_best_individuals(
                                self.best_train_ind,
                                self.best_test_ind,
                                best_train_metrics,
                                best_test_metrics
                            )
                    except Exception as e:
                        self.log(f"Ошибка при оценке особи: {e}")
                        ind.fitness.values = (0.0,)
                        fitnesses.append(0.0)
                if not self.ga_running:
                    break
                offspring = toolbox.select(pop, len(pop))
                offspring = list(map(toolbox.clone, offspring))
                for child1, child2 in zip(offspring[::2], offspring[1::2]):
                    if random.random() < 0.5:
                        toolbox.mate(child1, child2)
                        del child1.fitness.values
                        del child2.fitness.values
                for mutant in offspring:
                    if random.random() < 0.2:
                        toolbox.mutate(mutant)
                        del mutant.fitness.values
                pop[:] = offspring
                fits = [ind.fitness.values[0] for ind in pop if ind.fitness.valid]
                if len(fits) > 0:
                    self.log(f"\nСтатистика поколения {self.current_generation}:")
                    self.log(f"  Min: {min(fits):.3f}, Avg: {sum(fits) / len(fits):.3f}, Max: {max(fits):.3f}")
            if self.ga_running:
                self.log("\n=== ЭВОЛЮЦИЯ ЗАВЕРШЕНА ===")
                self.log(f"Общее время выполнения: {time.time() - self.start_time:.2f} секунд")
                if hof_train.items and hof_test.items:
                    self.log("\n=== ЛУЧШАЯ ОСОБЬ ПО ОБУЧЕНИЮ ===")
                    metrics_train, metrics_test, _ = self.mlp_evaluator.eval_mlp(self.best_train_ind)
                    self.log_individual(ngen, 0, 1, self.best_train_ind, metrics_train, metrics_test)
                    self.log("\n=== ЛУЧШАЯ ОСОБЬ ПО ТЕСТИРОВАНИЮ ===")
                    metrics_train, metrics_test, _ = self.mlp_evaluator.eval_mlp(self.best_test_ind)
                    self.log_individual(ngen, 0, 1, self.best_test_ind, metrics_train, metrics_test)
        finally:
            self.ga_running = False
            self.root.after(0, lambda: self.run_button.configure(state="normal"))
            self.root.after(0, lambda: self.stop_button.configure(state="disabled"))

    def run_knn(self):
        if self.data is None:
            self.knn_log("Ошибка: данные не загружены!")
            return
        try:
            self.knn_log_text.delete("1.0", tk.END)
            self.knn_log("=== ЗАПУСК KNN ===")
            X = self.data.iloc[:, :-1].values
            y = self.data.iloc[:, -1].values
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            k = int(self.knn_k_entry.get())
            metric = self.knn_metric_var.get()
            weights = self.knn_weights_var.get()
            self.knn_log(f"Параметры: k={k}, metric={metric}, weights={weights}")
            knn = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)
            knn.fit(X_train, y_train)
            y_pred = knn.predict(X_test)
            accuracy = knn.score(X_test, y_test)
            self.knn_log(f"\nРезультаты:")
            self.knn_log(f"Accuracy: {accuracy:.4f}")
            self.knn_log(f"Количество классов: {len(np.unique(y))}")
            self.knn_log(f"Размер тестовой выборки: {len(y_test)}")
        except Exception as e:
            self.knn_log(f"Ошибка: {str(e)}")

    def run_kmeans(self):
        if self.data is None:
            self.kmeans_log("Ошибка: данные не загружены!")
            return
        try:
            self.kmeans_log_text.delete("1.0", tk.END)
            self.kmeans_log("=== ЗАПУСК K-MEANS ===")
            X = self.data.iloc[:, :-1].values
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            k = int(self.kmeans_k_entry.get())
            max_iter = int(self.kmeans_max_iter_entry.get())
            algorithm = self.kmeans_algorithm_var.get()
            self.kmeans_log(f"Параметры: k={k}, max_iter={max_iter}, algorithm={algorithm}")
            kmeans = KMeans(n_clusters=k, max_iter=max_iter, algorithm=algorithm, random_state=42)
            kmeans.fit(X_scaled)
            silhouette = silhouette_score(X_scaled, kmeans.labels_)
            self.kmeans_log(f"\nРезультаты:")
            self.kmeans_log(f"Количество кластеров: {k}")
            self.kmeans_log(f"Silhouette Score: {silhouette:.4f}")
            self.kmeans_log(f"Инерция: {kmeans.inertia_:.4f}")
            self.kmeans_log(f"Количество итераций: {kmeans.n_iter_}")
        except Exception as e:
            self.kmeans_log(f"Ошибка: {str(e)}")

    def load_csv_knn(self):
        from tkinter import filedialog
        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if file_path:
            try:
                separators = [';', ',', '\t', '|']
                self.data = None
                for sep in separators:
                    try:
                        self.data = pd.read_csv(file_path, sep=sep)
                        if len(self.data.columns) >= 2:  # Минимум 2 столбца
                            self.knn_log(f"Успешно загружено с разделителем: '{sep}'")
                            break
                    except:
                        continue
                if self.data is None:
                    self.knn_log("Не удалось определить разделитель файла!")
                    return
                self.knn_log("=== ЗАГРУЗКА ДАННЫХ ДЛЯ KNN ===")
                self.knn_log(f"Данные загружены из файла: {file_path}")
                self.knn_log(f"Размер данных: {self.data.shape}")
                self.knn_log(f"Столбцы: {list(self.data.columns)}")
                if len(self.data.columns) == 1:
                    self.knn_log("Попытка разбить данные по точке с запятой...")
                    split_data = self.data.iloc[:, 0].str.split(';', expand=True)
                    if split_data.shape[1] >= 3:
                        self.data = split_data
                        self.knn_log(f"Новый размер данных: {self.data.shape}")
                        self.knn_log(f"Новые столбцы: {list(self.data.columns)}")
                if len(self.data.columns) < 3:
                    self.knn_log("Ошибка: файл должен содержать минимум 3 столбца!")
                    self.knn_log("Формат: координата1, координата2, класс")
                    self.knn_log("Проверьте разделитель в CSV файле (должен быть , или ;)")
                    self.data = None
                    return
                if len(self.data.columns) > 3:
                    self.knn_log(f"Обнаружено {len(self.data.columns)} столбцов, беру первые 3")
                    self.data = self.data.iloc[:, :3]
                self.data.columns = ['coord1', 'coord2', 'class']
                for col in ['coord1', 'coord2']:
                    self.data[col] = pd.to_numeric(self.data[col], errors='coerce')
                self.data = self.data.dropna()
                for i, col in enumerate(['coord1', 'coord2']):
                    if not pd.api.types.is_numeric_dtype(self.data[col]):
                        self.knn_log(f"Ошибка: столбец {col} должен быть числовым!")
                        self.data = None
                        return
                classes = self.data['class'].unique()
                self.knn_log(f"Количество классов: {len(classes)}")
                self.knn_log(f"Классы: {classes}")
                self.plot_knn_original_data()
                self.knn_log("Данные успешно загружены и проверены!")
            except Exception as e:
                self.knn_log(f"Ошибка при загрузке файла: {e}")
                import traceback
                self.knn_log(traceback.format_exc())
                self.data = None

    def register_knn_operators(self, toolbox):
        try:
            crossover_method = self.knn_crossover_var.get()
            if crossover_method == 'cxBlend':
                toolbox.register("mate", tools.cxBlend, alpha=0.5)
            elif crossover_method == 'cxOnePoint':
                toolbox.register("mate", tools.cxOnePoint)
            elif crossover_method == 'cxTwoPoint':
                toolbox.register("mate", tools.cxTwoPoint)
            elif crossover_method == 'cxUniform':
                toolbox.register("mate", tools.cxUniform, indpb=0.5)
            elif crossover_method == 'cxSimulatedBinary':
                toolbox.register("mate", tools.cxSimulatedBinaryBounded, eta=0.5,
                                 low=[1, 0, 0],
                                 up=[int(self.knn_max_k_entry.get()),
                                     len(self.get_knn_metrics()) - 1,
                                     len(self.get_knn_weights()) - 1])
            mutation_method = self.knn_mutation_var.get()
            available_metrics = self.get_knn_metrics()
            available_weights = self.get_knn_weights()
            min_k = int(self.knn_min_k_entry.get())
            max_k = int(self.knn_max_k_entry.get())
            if mutation_method == 'mutGaussian':
                toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1, indpb=0.2)
            elif mutation_method == 'mutUniformInt':
                toolbox.register("mutate", tools.mutUniformInt,
                                 low=[min_k, 0, 0],
                                 up=[max_k,
                                     len(available_metrics) - 1 if available_metrics else 0,
                                     len(available_weights) - 1 if available_weights else 0],
                                 indpb=0.2)
            elif mutation_method == 'mutShuffleIndexes':
                toolbox.register("mutate", tools.mutShuffleIndexes, indpb=0.2)
            elif mutation_method == 'mutFlipBit':
                toolbox.register("mutate", tools.mutFlipBit, indpb=0.2)
            elif mutation_method == 'mutPolynomialBounded':
                toolbox.register("mutate", tools.mutPolynomialBounded,
                                 eta=1.0,
                                 low=[min_k, 0, 0],
                                 up=[max_k,
                                     len(available_metrics) - 1 if available_metrics else 0,
                                     len(available_weights) - 1 if available_weights else 0],
                                 indpb=0.2)
            selection_method = self.knn_selection_var.get()
            if selection_method == 'selTournament':
                toolbox.register("select", tools.selTournament, tournsize=3)
            elif selection_method == 'selRoulette':
                toolbox.register("select", tools.selRoulette)
            elif selection_method == 'selBest':
                toolbox.register("select", tools.selBest)
            elif selection_method == 'selRandom':
                toolbox.register("select", tools.selRandom)
            elif selection_method == 'selStochasticUniversalSampling':
                toolbox.register("select", tools.selStochasticUniversalSampling)
            self.knn_log(
                f"Операторы успешно зарегистрированы: {crossover_method}, {mutation_method}, {selection_method}")
        except Exception as e:
            self.knn_log(f"Ошибка при регистрации операторов: {e}")
            raise

    def plot_knn_original_data(self):
        if self.data is None:
            return
        for widget in self.knn_original_frame.winfo_children():
            if isinstance(widget, FigureCanvasTkAgg):
                widget.get_tk_widget().destroy()
        fig, ax = plt.subplots(figsize=(4, 3))
        X = self.data[['coord1', 'coord2']].values
        y = self.data['class'].values
        scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', alpha=0.7, s=50)
        ax.set_title("ИСХОДНЫЕ ДАННЫЕ\n(Все точки до обучения)", fontsize=10, pad=10)
        ax.set_xlabel("Координата 1")
        ax.set_ylabel("Координата 2")
        plt.colorbar(scatter, ax=ax)
        plt.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.knn_original_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def get_knn_metrics(self):
        return [metric for metric, var in self.knn_metric_vars.items() if var.get() == 1]

    def get_knn_weights(self):
        return [weight for weight, var in self.knn_weights_vars.items() if var.get() == 1]

    def init_knn_individual(self, icls):
        min_k = int(self.knn_min_k_entry.get())
        max_k = int(self.knn_max_k_entry.get())
        available_metrics = self.get_knn_metrics()
        available_weights = self.get_knn_weights()
        if not available_metrics:
            available_metrics = ['euclidean']
        if not available_weights:
            available_weights = ['uniform']
        metric_idx = random.randint(0, len(available_metrics) - 1) if available_metrics else 0
        weights_idx = random.randint(0, len(available_weights) - 1) if available_weights else 0
        individual = [
            random.randint(min_k, max_k),
            metric_idx,
            weights_idx
        ]
        return icls(individual)

    def start_knn_ga(self):
        if self.data is None:
            self.knn_log("Ошибка: данные не загружены!")
            return
        if self.ga_running:
            self.knn_log("ГА уже запущен!")
            return
        X = self.data[['coord1', 'coord2']].values
        y = self.data['class'].values
        self.knn_log(f"Размер данных: X={X.shape}, y={y.shape}")
        self.knn_log(f"Количество признаков: {X.shape[1]}")
        self.knn_log(f"Количество классов: {len(np.unique(y))}")
        if X.shape[1] != 2:
            self.knn_log("Ошибка: данные должны содержать ровно 2 признака!")
            return
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        self.knn_log_text.delete("1.0", tk.END)
        self.knn_log("=== НАЧАЛО ЭВОЛЮЦИИ KNN ===")
        self.knn_log(f"Обучающая выборка: {self.X_train.shape}")
        self.knn_log(f"Тестовая выборка: {self.X_test.shape}")
        self.knn_log(f"Метод скрещивания: {self.knn_crossover_var.get()}")
        self.knn_log(f"Метод мутации: {self.knn_mutation_var.get()}")
        self.knn_log(f"Метод селекции: {self.knn_selection_var.get()}")
        try:
            creator.create("FitnessTrain", base.Fitness, weights=(1.0,))
            creator.create("FitnessTest", base.Fitness, weights=(1.0,))
            creator.create("IndividualTrain", list, fitness=creator.FitnessTrain)
            creator.create("IndividualTest", list, fitness=creator.FitnessTest)
        except:
            pass
        toolbox = base.Toolbox()
        toolbox.register("individual", lambda icls: self.init_knn_individual(icls), creator.IndividualTrain)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("evaluate", self.knn_evaluator.evaluate)
        self.register_knn_operators(toolbox)
        self.ga_running = True
        self.knn_run_ga_button.configure(state="disabled")
        self.knn_stop_ga_button.configure(state="normal")
        ga_thread = threading.Thread(
            target=self.run_knn_ga,
            args=(toolbox, int(self.knn_gen_entry.get()), int(self.knn_pop_entry.get()))
        )
        ga_thread.daemon = True
        ga_thread.start()
        self.knn_log("Поток ГА запущен...")
    def run_knn_ga(self, toolbox, ngen, pop_size):
        try:
            pop = toolbox.population(n=pop_size)
            hof_train = tools.HallOfFame(1)
            hof_test = tools.HallOfFame(1)
            self.root.after(0, lambda: self.knn_log(f"\n=== ЗАПУСК ГА ==="))
            self.root.after(0, lambda: self.knn_log(f"Размер популяции: {pop_size}"))
            self.root.after(0, lambda: self.knn_log(f"Количество поколений: {ngen}"))
            for gen in range(ngen):
                if not self.ga_running:
                    break
                self.root.after(0, lambda: self.knn_log(f"\n=== ПОКОЛЕНИЕ {gen + 1}/{ngen} ==="))
                invalid_ind = [ind for ind in pop if not ind.fitness.valid]
                self.root.after(0, lambda: self.knn_log(f"Особей для оценки: {len(invalid_ind)}"))
                for idx, ind in enumerate(invalid_ind):
                    if not self.ga_running:
                        break

                    try:
                        if not hasattr(self, 'X_train') or self.X_train.shape[1] == 0:
                            self.root.after(0, lambda: self.knn_log("Ошибка: данные не загружены!"))
                            break
                        ind_train, ind_test = toolbox.evaluate(ind)
                        metrics_train, metrics_test, model = self.knn_evaluator.eval_knn(ind)
                        pop[idx] = ind_train
                        self.root.after(0,
                                        lambda idx=idx, ind=ind, metrics_train=metrics_train, metrics_test=metrics_test:
                                        self.log_knn_individual(gen + 1, idx, pop_size, ind, metrics_train,
                                                                metrics_test))
                        self.root.after(0, lambda model=model: self.update_knn_plots(model, is_best=False))
                        if not hof_train or ind_train.fitness.values[0] > hof_train[0].fitness.values[0]:
                            hof_train.update([ind_train])
                            self.knn_best_train_ind = ind
                            self.knn_best_train_metrics = metrics_train
                        if not hof_test or ind_test.fitness.values[0] > hof_test[0].fitness.values[0]:
                            hof_test.update([ind_test])
                            self.knn_best_test_ind = ind
                            self.knn_best_test_metrics = metrics_test
                            self.root.after(0, lambda model=model: self.update_knn_plots(model, is_best=True))
                        self.root.after(0, lambda: self.update_knn_best_individuals())
                    except Exception as e:
                        self.root.after(0, lambda e=e, idx=idx: self.knn_log(f"Ошибка при оценке особи {idx}: {e}"))
                        ind.fitness.values = (0.0,)
                if not self.ga_running:
                    break
                self.root.after(0, lambda: self.knn_log("Селекция и размножение..."))
                offspring = toolbox.select(pop, len(pop))
                offspring = list(map(toolbox.clone, offspring))
                crossover_count = 0
                for child1, child2 in zip(offspring[::2], offspring[1::2]):
                    if random.random() < 0.7:
                        toolbox.mate(child1, child2)
                        del child1.fitness.values
                        del child2.fitness.values
                        crossover_count += 1
                self.root.after(0, lambda: self.knn_log(f"Выполнено скрещиваний: {crossover_count}"))
                mutation_count = 0
                for mutant in offspring:
                    if random.random() < 0.2:
                        toolbox.mutate(mutant)
                        del mutant.fitness.values
                        mutation_count += 1
                self.root.after(0, lambda: self.knn_log(f"Выполнено мутаций: {mutation_count}"))
                pop[:] = offspring
                fits = [ind.fitness.values[0] for ind in pop if ind.fitness.valid]
                if fits:
                    self.root.after(0, lambda: self.knn_log(
                        f"Статистика: Min={min(fits):.3f}, Avg={sum(fits) / len(fits):.3f}, Max={max(fits):.3f}"
                    ))
            if self.ga_running:
                self.root.after(0, lambda: self.knn_log("\n=== ЭВОЛЮЦИЯ ЗАВЕРШЕНА ==="))
        except Exception as e:
            self.root.after(0, lambda e=e: self.knn_log(f"Критическая ошибка в ГА: {e}"))
            import traceback
            self.root.after(0, lambda: self.knn_log(traceback.format_exc()))
        finally:
            self.ga_running = False
            self.root.after(0, lambda: self.knn_run_ga_button.configure(state="normal"))
            self.root.after(0, lambda: self.knn_stop_ga_button.configure(state="disabled"))
    def log_knn_individual(self, gen, idx, pop_size, individual, metrics_train, metrics_test):
        k = int(individual[0])
        metric_idx = int(individual[1])
        weights_idx = int(individual[2])
        available_metrics = self.get_knn_metrics()
        available_weights = self.get_knn_weights()
        metric = available_metrics[metric_idx % len(available_metrics)] if available_metrics else "euclidean"
        weights = available_weights[weights_idx % len(available_weights)] if available_weights else "uniform"
        self.knn_log(f"\nОсобь {idx + 1}/{pop_size}:")
        self.knn_log(f"k={k}, metric={metric}, weights={weights}")
        self.knn_log(f"Train Accuracy: {metrics_train['accuracy']:.4f}")
        self.knn_log(f"Test Accuracy: {metrics_test['accuracy']:.4f}")
        self.knn_log(f"F1-score: {metrics_test['f1']:.4f}")

    def update_knn_best_individuals(self):
        if hasattr(self, 'knn_best_train_ind') and hasattr(self, 'knn_best_train_metrics'):
            k_train = int(self.knn_best_train_ind[0])
            metric_idx_train = int(self.knn_best_train_ind[1])
            weights_idx_train = int(self.knn_best_train_ind[2])
            available_metrics = self.get_knn_metrics()
            available_weights = self.get_knn_weights()
            metric_train = available_metrics[
                metric_idx_train % len(available_metrics)] if available_metrics else "euclidean"
            weights_train = available_weights[
                weights_idx_train % len(available_weights)] if available_weights else "uniform"
            self.knn_best_train_text.delete("1.0", tk.END)
            self.knn_best_train_text.insert(tk.END, "=== ЛУЧШИЕ ГИПЕРПАРАМЕТРЫ ===\n\n")
            self.knn_best_train_text.insert(tk.END, f"k: {k_train}\n")
            self.knn_best_train_text.insert(tk.END, f"Метрика: {metric_train}\n")
            self.knn_best_train_text.insert(tk.END, f"Веса: {weights_train}\n\n")
            self.knn_best_train_text.insert(tk.END, "=== МЕТРИКИ НА ОБУЧЕНИИ ===\n")
            self.knn_best_train_text.insert(tk.END, f"Accuracy: {self.knn_best_train_metrics['accuracy']:.4f}\n")
            self.knn_best_train_text.insert(tk.END, f"Precision: {self.knn_best_train_metrics['precision']:.4f}\n")
            self.knn_best_train_text.insert(tk.END, f"Recall: {self.knn_best_train_metrics['recall']:.4f}\n")
            self.knn_best_train_text.insert(tk.END, f"F1-score: {self.knn_best_train_metrics['f1']:.4f}")
        if hasattr(self, 'knn_best_test_ind') and hasattr(self, 'knn_best_test_metrics'):
            k_test = int(self.knn_best_test_ind[0])
            metric_idx_test = int(self.knn_best_test_ind[1])
            weights_idx_test = int(self.knn_best_test_ind[2])
            available_metrics = self.get_knn_metrics()
            available_weights = self.get_knn_weights()
            metric_test = available_metrics[
                metric_idx_test % len(available_metrics)] if available_metrics else "euclidean"
            weights_test = available_weights[
                weights_idx_test % len(available_weights)] if available_weights else "uniform"
            self.knn_best_test_text.delete("1.0", tk.END)
            self.knn_best_test_text.insert(tk.END, "=== ЛУЧШИЕ ГИПЕРПАРАМЕТРЫ ===\n\n")
            self.knn_best_test_text.insert(tk.END, f"k: {k_test}\n")
            self.knn_best_test_text.insert(tk.END, f"Метрика: {metric_test}\n")
            self.knn_best_test_text.insert(tk.END, f"Веса: {weights_test}\n\n")
            self.knn_best_test_text.insert(tk.END, "=== МЕТРИКИ НА ТЕСТИРОВАНИИ ===\n")
            self.knn_best_test_text.insert(tk.END, f"Accuracy: {self.knn_best_test_metrics['accuracy']:.4f}\n")
            self.knn_best_test_text.insert(tk.END, f"Precision: {self.knn_best_test_metrics['precision']:.4f}\n")
            self.knn_best_test_text.insert(tk.END, f"Recall: {self.knn_best_test_metrics['recall']:.4f}\n")
            self.knn_best_test_text.insert(tk.END, f"F1-score: {self.knn_best_test_metrics['f1']:.4f}")

    def update_knn_plots(self, model, is_best=False):
        if not (hasattr(self, 'X_train') and hasattr(self, 'y_train') and
                hasattr(self, 'X_test') and hasattr(self, 'y_test')):
            return
        if is_best:
            train_frame = self.knn_best_train_frame
            test_frame = self.knn_best_test_frame
            title_prefix = "ЛУЧШИЕ"
        else:
            train_frame = self.knn_current_train_frame
            test_frame = self.knn_current_test_frame
            title_prefix = "ТЕКУЩАЯ"
        for frame in [train_frame, test_frame]:
            for widget in frame.winfo_children():
                if isinstance(widget, FigureCanvasTkAgg):
                    widget.get_tk_widget().destroy()
        if self.knn_show_decision_var.get():
            x_min, x_max = self.X_train[:, 0].min() - 1, self.X_train[:, 0].max() + 1
            y_min, y_max = self.X_train[:, 1].min() - 1, self.X_train[:, 1].max() + 1
            xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))
            Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
            Z = Z.reshape(xx.shape)
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
            scatter = ax.scatter(self.X_train[:, 0], self.X_train[:, 1],
                                 c=self.y_train, cmap='viridis', alpha=0.7, s=50)
            ax.set_title(f"{title_prefix} - ОБУЧЕНИЕ", fontsize=10, pad=10)
            ax.set_xlabel("Координата 1")
            ax.set_ylabel("Координата 2")
            plt.colorbar(scatter, ax=ax)
            plt.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=train_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
        if self.knn_show_decision_var.get():
            x_min, x_max = self.X_test[:, 0].min() - 1, self.X_test[:, 0].max() + 1
            y_min, y_max = self.X_test[:, 1].min() - 1, self.X_test[:, 1].max() + 1
            xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))
            Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
            Z = Z.reshape(xx.shape)
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
            scatter = ax.scatter(self.X_test[:, 0], self.X_test[:, 1],
                                 c=self.y_test, cmap='viridis', alpha=0.7, s=50)
            ax.set_title(f"{title_prefix} - ТЕСТИРОВАНИЕ", fontsize=10, pad=10)
            ax.set_xlabel("Координата 1")
            ax.set_ylabel("Координата 2")
            plt.colorbar(scatter, ax=ax)
            plt.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=test_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

    def stop_knn_ga(self):
        self.ga_running = False
        self.knn_run_ga_button.configure(state="normal")
        self.knn_stop_ga_button.configure(state="disabled")
        self.knn_log("\n=== ЭВОЛЮЦИЯ ПРЕРВАНА ПОЛЬЗОВАТЕЛЕМ ===")

    def load_csv_kmeans(self):
        from tkinter import filedialog
        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if file_path:
            try:
                self.kmeans_data = pd.read_csv(file_path, sep=';')
                if len(self.kmeans_data.columns) != 3:
                    self.kmeans_log("Ошибка: файл должен содержать 3 столбца!")
                    self.kmeans_log(f"Найдено столбцов: {len(self.kmeans_data.columns)}")
                    return
                self.kmeans_log("=== ДАННЫЕ ЗАГРУЖЕНЫ ===")
                self.kmeans_log(f"Файл: {file_path}")
                self.kmeans_log(f"Размер данных: {self.kmeans_data.shape}")
                self.kmeans_log(f"Столбцы: {list(self.kmeans_data.columns)}")
                if self.kmeans_data.iloc[:, 2].dtype == 'object':
                    self.kmeans_log("Предупреждение: последний столбец содержит текстовые данные")
                self.kmeans_log(f"Уникальные значения в последнем столбце: {self.kmeans_data.iloc[:, 2].unique()}")
                self.plot_original_data_kmeans()
            except Exception as e:
                self.kmeans_log(f"Ошибка загрузки: {str(e)}")
                try:
                    self.kmeans_data = pd.read_csv(file_path)
                    if len(self.kmeans_data.columns) != 3:
                        self.kmeans_log("Попытка с разделителем запятая тоже не удалась")
                        return
                    self.kmeans_log("Данные загружены с разделителем запятая")
                    self.plot_original_data_kmeans()
                except Exception as e2:
                    self.kmeans_log(f"Ошибка при второй попытке: {str(e2)}")

    def plot_original_data_kmeans(self):
        if hasattr(self, 'kmeans_data') and self.kmeans_data is not None:
            for widget in self.kmeans_original_frame.winfo_children():
                widget.destroy()
            X = self.kmeans_data.iloc[:, :2].values
            y = self.kmeans_data.iloc[:, 2].values
            fig, ax = plt.subplots(figsize=(5, 4))
            scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', s=30)
            ax.set_title('Исходные данные')
            ax.set_xlabel('Feature 1')
            ax.set_ylabel('Feature 2')
            plt.colorbar(scatter, ax=ax)
            canvas = FigureCanvasTkAgg(fig, master=self.kmeans_original_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

    def start_kmeans_ga(self):
        if not hasattr(self, 'kmeans_data') or self.kmeans_data is None:
            self.kmeans_log("Ошибка: данные не загружены!")
            return
        if self.kmeans_evaluator.ga_running:
            return

        self.kmeans_evaluator.ga_running = True
        self.kmeans_run_ga_button.configure(state="disabled")
        self.kmeans_stop_ga_button.configure(state="normal")
        ga_thread = threading.Thread(target=self.run_kmeans_ga)
        ga_thread.daemon = True
        ga_thread.start()

    def stop_kmeans_ga(self):
        self.kmeans_evaluator.ga_running = False
        self.kmeans_run_ga_button.configure(state="normal")
        self.kmeans_stop_ga_button.configure(state="disabled")
        self.kmeans_log("=== ГА ОСТАНОВЛЕН ===")

    def run_kmeans_ga(self):
        try:
            X = self.kmeans_data.iloc[:, :2].values
            y = self.kmeans_data.iloc[:, 2].values if len(self.kmeans_data.columns) > 2 else None
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y if y is not None else None
            )
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            if hasattr(creator, 'FitnessMax'):
                del creator.FitnessMax
            if hasattr(creator, 'Individual'):
                del creator.Individual
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
            creator.create("Individual", list, fitness=creator.FitnessMax)
            toolbox = base.Toolbox()
            min_k = int(self.kmeans_min_k_entry.get())
            max_k = int(self.kmeans_max_k_entry.get())
            min_iter = int(self.kmeans_min_iter_entry.get())
            max_iter = int(self.kmeans_max_iter_entry.get())
            min_n_init = int(self.kmeans_min_n_init_entry.get())
            max_n_init = int(self.kmeans_max_n_init_entry.get())
            min_tol = float(self.kmeans_min_tol_entry.get())
            max_tol = float(self.kmeans_max_tol_entry.get())
            toolbox.register("n_clusters", random.randint, min_k, max_k)
            toolbox.register("init_method", random.randint, 0, 1)
            toolbox.register("max_iter_val", random.randint, min_iter, max_iter)
            toolbox.register("n_init_val", random.randint, min_n_init, max_n_init)
            toolbox.register("tol_val", random.uniform, min_tol, max_tol)
            toolbox.register("individual", tools.initCycle, creator.Individual,
                             (toolbox.n_clusters, toolbox.init_method,
                              toolbox.max_iter_val, toolbox.n_init_val, toolbox.tol_val), n=1)
            toolbox.register("population", tools.initRepeat, list, toolbox.individual)
            self.register_kmeans_operators(toolbox, min_k, max_k, min_iter, max_iter, min_n_init, max_n_init, min_tol,
                                           max_tol)
            def evaluate(individual):
                return self.kmeans_evaluator.evaluate_kmeans(
                    individual, X_train_scaled, X_test_scaled, gen, idx, len(invalid_ind)
                )
            toolbox.register("evaluate", evaluate)
            ngen = int(self.kmeans_gen_entry.get())
            pop_size = int(self.kmeans_pop_entry.get())
            pop = toolbox.population(n=pop_size)
            best_train_score = best_test_score = -1
            best_train_individual = best_test_individual = None

            self.kmeans_log("=== ЗАПУСК ГА ДЛЯ K-MEANS ===")
            self.kmeans_log(f"Поколений: {ngen}, Размер популяции: {pop_size}")
            self.kmeans_log(f"Обучающая выборка: {X_train_scaled.shape}")
            self.kmeans_log(f"Тестовая выборка: {X_test_scaled.shape}")
            self.kmeans_log("=" * 50)
            for gen in range(ngen):
                if not self.kmeans_evaluator.ga_running:
                    break
                self.kmeans_log(f"\n=== ПОКОЛЕНИЕ {gen + 1}/{ngen} ===")
                fitnesses = []
                invalid_ind = [ind for ind in pop if not ind.fitness.valid]
                for idx, ind in enumerate(invalid_ind):
                    if not self.kmeans_evaluator.ga_running:
                        break
                    fitness = toolbox.evaluate(ind)
                    ind.fitness.values = (fitness,)
                    fitnesses.append(fitness)
                if not self.kmeans_evaluator.ga_running:
                    break
                offspring = toolbox.select(pop, len(pop))
                offspring = list(map(toolbox.clone, offspring))
                for child1, child2 in zip(offspring[::2], offspring[1::2]):
                    if random.random() < 0.7:
                        toolbox.mate(child1, child2)
                        del child1.fitness.values
                        del child2.fitness.values
                for mutant in offspring:
                    if random.random() < 0.2:
                        toolbox.mutate(mutant)
                        del mutant.fitness.values
                pop[:] = offspring
                if fitnesses:
                    valid_fitnesses = [f for f in fitnesses if f > -1]
                    if valid_fitnesses:
                        avg_fitness = np.mean(valid_fitnesses)
                        max_fitness = np.max(valid_fitnesses)
                        self.kmeans_log(f"Поколение {gen + 1}: Avg={avg_fitness:.4f}, Max={max_fitness:.4f}")
                if gen % 5 == 0 and self.kmeans_evaluator.best_train_individual and self.kmeans_evaluator.best_test_individual:
                    self.kmeans_evaluator.plot_best_clustering(X_train_scaled, X_test_scaled,
                                                               self.kmeans_evaluator.best_train_individual,
                                                               self.kmeans_evaluator.best_test_individual)

            if self.kmeans_evaluator.ga_running and self.kmeans_evaluator.best_train_individual and self.kmeans_evaluator.best_test_individual:
                self.kmeans_evaluator.plot_best_clustering(X_train_scaled, X_test_scaled,
                                                           self.kmeans_evaluator.best_train_individual,
                                                           self.kmeans_evaluator.best_test_individual)
            if self.kmeans_evaluator.ga_running:
                self.kmeans_log("\n=== ГА ЗАВЕРШЕН ===")
                self.kmeans_log(f"Лучший silhouette score (обучение): {self.kmeans_evaluator.best_train_score:.4f}")
                self.kmeans_log(f"Лучший silhouette score (тестирование): {self.kmeans_evaluator.best_test_score:.4f}")
        except Exception as e:
            self.kmeans_log(f"Ошибка в ГА: {str(e)}")
        finally:
            self.kmeans_evaluator.ga_running = False
            self.root.after(0, lambda: self.kmeans_run_ga_button.configure(state="normal"))
            self.root.after(0, lambda: self.kmeans_stop_ga_button.configure(state="disabled"))
    def register_kmeans_operators(self, toolbox, min_k, max_k, min_iter, max_iter, min_n_init, max_n_init, min_tol,
                                  max_tol):
        crossover_method = self.kmeans_crossover_var.get()
        if crossover_method == 'cxBlend':
            toolbox.register("mate", tools.cxBlend, alpha=0.5)
        elif crossover_method == 'cxOnePoint':
            toolbox.register("mate", tools.cxOnePoint)
        elif crossover_method == 'cxTwoPoint':
            toolbox.register("mate", tools.cxTwoPoint)
        elif crossover_method == 'cxUniform':
            toolbox.register("mate", tools.cxUniform, indpb=0.5)
        else:
            toolbox.register("mate", tools.cxSimulatedBinaryBounded, eta=10.0,
                             low=[min_k, 0, min_iter, min_n_init, min_tol],
                             up=[max_k, 1, max_iter, max_n_init, max_tol])
        mutation_method = self.kmeans_mutation_var.get()
        if mutation_method == 'mutGaussian':
            toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1, indpb=0.2)
        elif mutation_method == 'mutUniformInt':
            toolbox.register("mutate", tools.mutUniformInt,
                             low=[min_k, 0, min_iter, min_n_init, min_tol],
                             up=[max_k, 1, max_iter, max_n_init, max_tol], indpb=0.2)
        elif mutation_method == 'mutShuffleIndexes':
            toolbox.register("mutate", tools.mutShuffleIndexes, indpb=0.2)
        elif mutation_method == 'mutFlipBit':
            toolbox.register("mutate", tools.mutFlipBit, indpb=0.1)
        else:
            toolbox.register("mutate", tools.mutPolynomialBounded, eta=10.0,
                             low=[min_k, 0, min_iter, min_n_init, min_tol],
                             up=[max_k, 1, max_iter, max_n_init, max_tol], indpb=0.2)
        selection_method = self.kmeans_selection_var.get()
        if selection_method == 'selTournament':
            toolbox.register("select", tools.selTournament, tournsize=3)
        elif selection_method == 'selRoulette':
            toolbox.register("select", tools.selRoulette)
        elif selection_method == 'selBest':
            toolbox.register("select", tools.selBest)
        elif selection_method == 'selRandom':
            toolbox.register("select", tools.selRandom)
        else:
            toolbox.register("select", tools.selStochasticUniversalSampling)