from library_project import *

def create_mlp_tab(app):
    main_frame = ctk.CTkFrame(app.mlp_tab)
    main_frame.pack(fill="both", expand=True, padx=10, pady=10)

    # Левая панель с настройками
    settings_frame = ctk.CTkFrame(main_frame, width=300)
    settings_frame.pack(side="left", fill="y", padx=5, pady=5)
    settings_frame.pack_propagate(False)

    # Правая панель с результатами
    results_frame = ctk.CTkFrame(main_frame)
    results_frame.pack(side="right", fill="both", expand=True, padx=5, pady=5)

    # Настройки алгоритма
    algo_frame = ctk.CTkFrame(settings_frame)
    algo_frame.pack(fill="x", padx=5, pady=5)

    ctk.CTkLabel(algo_frame, text="Настройки ГА", font=("Arial", 14, "bold")).pack(anchor="w")

    # Параметры ГА
    ctk.CTkLabel(algo_frame, text="Поколения:").pack(anchor="w")
    app.gen_entry = ctk.CTkEntry(algo_frame)
    app.gen_entry.insert(0, "10")
    app.gen_entry.pack(fill="x")

    ctk.CTkLabel(algo_frame, text="Размер популяции:").pack(anchor="w")
    app.pop_entry = ctk.CTkEntry(algo_frame)
    app.pop_entry.insert(0, "20")
    app.pop_entry.pack(fill="x")

    # Методы скрещивания
    ctk.CTkLabel(algo_frame, text="Метод скрещивания:").pack(anchor="w")
    app.crossover_var = tk.StringVar(value=app.default_settings['crossover_method'])
    crossover_options = ['cxBlend', 'cxOnePoint', 'cxTwoPoint', 'cxUniform', 'cxSimulatedBinary']
    crossover_menu = ctk.CTkOptionMenu(algo_frame, variable=app.crossover_var, values=crossover_options)
    crossover_menu.pack(fill="x")

    # Методы мутации
    ctk.CTkLabel(algo_frame, text="Метод мутации:").pack(anchor="w")
    app.mutation_var = tk.StringVar(value=app.default_settings['mutation_method'])
    mutation_options = ['mutGaussian', 'mutUniformInt', 'mutShuffleIndexes', 'mutFlipBit', 'mutPolynomialBounded']
    mutation_menu = ctk.CTkOptionMenu(algo_frame, variable=app.mutation_var, values=mutation_options)
    mutation_menu.pack(fill="x")

    # Методы селекции
    ctk.CTkLabel(algo_frame, text="Метод селекции:").pack(anchor="w")
    app.selection_var = tk.StringVar(value=app.default_settings['selection_method'])
    selection_options = ['selTournament', 'selRoulette', 'selBest', 'selRandom', 'selStochasticUniversalSampling']
    selection_menu = ctk.CTkOptionMenu(algo_frame, variable=app.selection_var, values=selection_options)
    selection_menu.pack(fill="x")

    # Настройки нейросети
    nn_frame = ctk.CTkFrame(settings_frame)
    nn_frame.pack(fill="x", padx=10, pady=10)

    ctk.CTkLabel(nn_frame, text="Настройки MLP", font=("Arial", 14, "bold")).pack(anchor="w")

    # Количество слоев
    ctk.CTkLabel(nn_frame, text="Количество слоев (мин/макс):").pack(anchor="w")
    layers_frame = ctk.CTkFrame(nn_frame, fg_color="transparent")
    layers_frame.pack(fill="x")
    app.min_layers_entry = ctk.CTkEntry(layers_frame, width=60)
    app.min_layers_entry.insert(0, str(app.default_settings['min_layers']))
    app.min_layers_entry.pack(side="left", padx=2)
    app.max_layers_entry = ctk.CTkEntry(layers_frame, width=60)
    app.max_layers_entry.insert(0, str(app.default_settings['max_layers']))
    app.max_layers_entry.pack(side="left", padx=2)

    # Количество нейронов
    ctk.CTkLabel(nn_frame, text="Нейронов в слое (мин/макс):").pack(anchor="w")
    neurons_frame = ctk.CTkFrame(nn_frame, fg_color="transparent")
    neurons_frame.pack(fill="x")
    app.min_neurons_entry = ctk.CTkEntry(neurons_frame, width=60)
    app.min_neurons_entry.insert(0, str(app.default_settings['min_neurons']))
    app.min_neurons_entry.pack(side="left", padx=2)
    app.max_neurons_entry = ctk.CTkEntry(neurons_frame, width=60)
    app.max_neurons_entry.insert(0, str(app.default_settings['max_neurons']))
    app.max_neurons_entry.pack(side="left", padx=2)

    # Learning rate
    ctk.CTkLabel(nn_frame, text="Learning rate (мин/макс):").pack(anchor="w")
    lr_frame = ctk.CTkFrame(nn_frame, fg_color="transparent")
    lr_frame.pack(fill="x")
    app.min_lr_entry = ctk.CTkEntry(lr_frame, width=60)
    app.min_lr_entry.insert(0, str(app.default_settings['min_lr']))
    app.min_lr_entry.pack(side="left", padx=2)
    app.max_lr_entry = ctk.CTkEntry(lr_frame, width=60)
    app.max_lr_entry.insert(0, str(app.default_settings['max_lr']))
    app.max_lr_entry.pack(side="left", padx=2)

    # Эпохи обучения
    ctk.CTkLabel(nn_frame, text="Эпохи обучения (мин/макс):").pack(anchor="w")
    epochs_frame = ctk.CTkFrame(nn_frame, fg_color="transparent")
    epochs_frame.pack(fill="x")
    app.min_epochs_entry = ctk.CTkEntry(epochs_frame, width=60)
    app.min_epochs_entry.insert(0, str(app.default_settings['min_epochs']))
    app.min_epochs_entry.pack(side="left", padx=2)
    app.max_epochs_entry = ctk.CTkEntry(epochs_frame, width=60)
    app.max_epochs_entry.insert(0, str(app.default_settings['max_epochs']))
    app.max_epochs_entry.pack(side="left", padx=2)

    # Функции активации
    ctk.CTkLabel(nn_frame, text="Функции активации:").pack(anchor="w")
    app.activation_vars = []
    activation_frame = ctk.CTkFrame(nn_frame, fg_color="transparent")
    activation_frame.pack(fill="x", pady=5)

    # Создаем два ряда для чекбоксов
    row1_frame = ctk.CTkFrame(activation_frame, fg_color="transparent")
    row1_frame.pack(fill="x")
    row2_frame = ctk.CTkFrame(activation_frame, fg_color="transparent")
    row2_frame.pack(fill="x")

    for i, func in enumerate(app.activation_functions):
        var = tk.IntVar(value=1)
        cb = ctk.CTkCheckBox(row1_frame if i < 3 else row2_frame, text=func, variable=var)
        cb.pack(side="left", padx=2, pady=2)
        app.activation_vars.append((func, var))

    # Кнопки управления
    button_frame = ctk.CTkFrame(settings_frame)
    button_frame.pack(fill="x", padx=5, pady=5)

    app.load_button = ctk.CTkButton(button_frame, text="Загрузить CSV", command=app.load_csv)
    app.load_button.pack(fill="x", pady=2)

    app.run_button = ctk.CTkButton(button_frame, text="Запустить ГА", command=app.start_ga)
    app.run_button.pack(fill="x", pady=2)

    app.stop_button = ctk.CTkButton(button_frame, text="Остановить", command=app.stop_ga, state="disabled")
    app.stop_button.pack(fill="x", pady=2)

    # Лог и результаты
    app.log_text = tk.Text(results_frame, height=20, width=100, font=('Courier', 10))
    app.log_text.pack(fill="both", expand=True, padx=5, pady=5)

    scrollbar = tk.Scrollbar(results_frame, command=app.log_text.yview)
    scrollbar.pack(side="right", fill='y')
    app.log_text['yscrollcommand'] = scrollbar.set

    # Лучшие результаты
    best_results_frame = ctk.CTkFrame(results_frame)
    best_results_frame.pack(fill="x", padx=5, pady=5)

    # Фрейм для лучших параметров по обучению
    app.best_train_frame = ctk.CTkFrame(best_results_frame)
    app.best_train_frame.pack(side="left", fill="both", expand=True, padx=5, pady=5)

    app.best_train_params = tk.Text(app.best_train_frame, height=8, width=40, font=('Courier', 10))
    app.best_train_params.pack(fill="both", expand=True)

    app.best_train_metrics = tk.Text(app.best_train_frame, height=8, width=40, font=('Courier', 10))
    app.best_train_metrics.pack(fill="both", expand=True)

    # Фрейм для лучших параметров по тестированию
    app.best_test_frame = ctk.CTkFrame(best_results_frame)
    app.best_test_frame.pack(side="left", fill="both", expand=True, padx=5, pady=5)

    app.best_test_params = tk.Text(app.best_test_frame, height=8, width=40, font=('Courier', 10))
    app.best_test_params.pack(fill="both", expand=True)

    app.best_test_metrics = tk.Text(app.best_test_frame, height=8, width=40, font=('Courier', 10))
    app.best_test_metrics.pack(fill="both", expand=True)

    # Матрицы ошибок
    cm_frame = ctk.CTkFrame(results_frame)
    cm_frame.pack(fill="both", expand=True, padx=5, pady=5)

    app.train_cm_frame = ctk.CTkFrame(cm_frame)
    app.train_cm_frame.pack(side="left", fill="both", expand=True, padx=5, pady=5)

    app.test_cm_frame = ctk.CTkFrame(cm_frame)
    app.test_cm_frame.pack(side="left", fill="both", expand=True, padx=5, pady=5)