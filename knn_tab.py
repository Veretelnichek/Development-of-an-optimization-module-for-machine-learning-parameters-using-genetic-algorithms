from library_project import *


def create_knn_tab(app):
    main_frame = ctk.CTkFrame(app.knn_tab)
    main_frame.pack(fill="both", expand=True, padx=10, pady=10)

    # Левая панель с настройками
    settings_frame = ctk.CTkFrame(main_frame, width=350)
    settings_frame.pack(side="left", fill="y", padx=5, pady=5)
    settings_frame.pack_propagate(False)

    # Правая панель с результатами
    results_frame = ctk.CTkFrame(main_frame)
    results_frame.pack(side="right", fill="both", expand=True, padx=5, pady=5)

    # Настройки ГА для KNN
    ga_frame = ctk.CTkFrame(settings_frame)
    ga_frame.pack(fill="x", padx=5, pady=5)

    ctk.CTkLabel(ga_frame, text="Настройки ГА для KNN", font=("Arial", 14, "bold")).pack(anchor="w")

    # Параметры ГА
    ctk.CTkLabel(ga_frame, text="Поколения:").pack(anchor="w")
    app.knn_gen_entry = ctk.CTkEntry(ga_frame)
    app.knn_gen_entry.insert(0, "10")
    app.knn_gen_entry.pack(fill="x")

    ctk.CTkLabel(ga_frame, text="Размер популяции:").pack(anchor="w")
    app.knn_pop_entry = ctk.CTkEntry(ga_frame)
    app.knn_pop_entry.insert(0, "20")
    app.knn_pop_entry.pack(fill="x")

    # Методы скрещивания
    ctk.CTkLabel(ga_frame, text="Метод скрещивания:").pack(anchor="w", pady=(10, 0))
    app.knn_crossover_var = tk.StringVar(value='cxTwoPoint')
    crossover_options = ['cxBlend', 'cxOnePoint', 'cxTwoPoint', 'cxUniform', 'cxSimulatedBinary']
    crossover_menu = ctk.CTkOptionMenu(ga_frame, variable=app.knn_crossover_var, values=crossover_options)
    crossover_menu.pack(fill="x")

    # Методы мутации
    ctk.CTkLabel(ga_frame, text="Метод мутации:").pack(anchor="w", pady=(10, 0))
    app.knn_mutation_var = tk.StringVar(value='mutUniformInt')
    mutation_options = ['mutGaussian', 'mutUniformInt', 'mutShuffleIndexes', 'mutFlipBit', 'mutPolynomialBounded']
    mutation_menu = ctk.CTkOptionMenu(ga_frame, variable=app.knn_mutation_var, values=mutation_options)
    mutation_menu.pack(fill="x")

    # Методы селекции
    ctk.CTkLabel(ga_frame, text="Метод селекции:").pack(anchor="w", pady=(10, 0))
    app.knn_selection_var = tk.StringVar(value='selTournament')
    selection_options = ['selTournament', 'selRoulette', 'selBest', 'selRandom', 'selStochasticUniversalSampling']
    selection_menu = ctk.CTkOptionMenu(ga_frame, variable=app.knn_selection_var, values=selection_options)
    selection_menu.pack(fill="x")

    # Диапазон k
    ctk.CTkLabel(ga_frame, text="Диапазон k (мин/макс):").pack(anchor="w", pady=(10, 0))
    k_range_frame = ctk.CTkFrame(ga_frame, fg_color="transparent")
    k_range_frame.pack(fill="x")
    app.knn_min_k_entry = ctk.CTkEntry(k_range_frame, width=60)
    app.knn_min_k_entry.insert(0, "1")
    app.knn_min_k_entry.pack(side="left", padx=2)
    app.knn_max_k_entry = ctk.CTkEntry(k_range_frame, width=60)
    app.knn_max_k_entry.insert(0, "20")
    app.knn_max_k_entry.pack(side="left", padx=2)

    # Метрики расстояния (чекбоксы)
    ctk.CTkLabel(ga_frame, text="Метрики расстояния:").pack(anchor="w", pady=(10, 0))
    app.knn_metric_vars = {}
    metric_options = ['euclidean', 'manhattan', 'chebyshev', 'minkowski']
    metric_frame = ctk.CTkFrame(ga_frame, fg_color="transparent")
    metric_frame.pack(fill="x", padx=20)
    for metric in metric_options:
        var = tk.IntVar(value=1)
        cb = ctk.CTkCheckBox(metric_frame, text=metric, variable=var)
        cb.pack(anchor="w")
        app.knn_metric_vars[metric] = var

    # Веса (чекбоксы)
    ctk.CTkLabel(ga_frame, text="Веса:").pack(anchor="w", pady=(10, 0))
    app.knn_weights_vars = {}
    weights_options = ['uniform', 'distance']
    weights_frame = ctk.CTkFrame(ga_frame, fg_color="transparent")
    weights_frame.pack(fill="x", padx=20)
    for weight in weights_options:
        var = tk.IntVar(value=1)
        cb = ctk.CTkCheckBox(weights_frame, text=weight, variable=var)
        cb.pack(anchor="w")
        app.knn_weights_vars[weight] = var

    # Кнопки управления
    button_frame = ctk.CTkFrame(settings_frame)
    button_frame.pack(fill="x", padx=5, pady=5)

    app.knn_load_button = ctk.CTkButton(button_frame, text="Загрузить CSV", command=app.load_csv_knn)
    app.knn_load_button.pack(fill="x", pady=2)

    app.knn_run_ga_button = ctk.CTkButton(button_frame, text="Запустить ГА", command=app.start_knn_ga)
    app.knn_run_ga_button.pack(fill="x", pady=2)

    app.knn_stop_ga_button = ctk.CTkButton(button_frame, text="Остановить", command=app.stop_knn_ga, state="disabled")
    app.knn_stop_ga_button.pack(fill="x", pady=2)

    # Визуализация
    viz_frame = ctk.CTkFrame(settings_frame)
    viz_frame.pack(fill="x", padx=5, pady=5)

    app.knn_show_original_var = tk.IntVar(value=1)
    app.knn_show_decision_var = tk.IntVar(value=1)

    ctk.CTkCheckBox(viz_frame, text="Показывать исходные данные", variable=app.knn_show_original_var).pack(anchor="w")
    ctk.CTkCheckBox(viz_frame, text="Показывать разделение", variable=app.knn_show_decision_var).pack(anchor="w")

    # Правая панель с вкладками для лучшей организации
    notebook = ttk.Notebook(results_frame)
    notebook.pack(fill="both", expand=True, padx=5, pady=5)

    # Вкладка с графиками
    plots_tab = ctk.CTkFrame(notebook)
    notebook.add(plots_tab, text="Графики")

    # Вкладка с логами
    log_tab = ctk.CTkFrame(notebook)
    notebook.add(log_tab, text="Логи")

    # Вкладка с лучшими параметрами
    best_tab = ctk.CTkFrame(notebook)
    notebook.add(best_tab, text="Лучшие параметры")

    # Графики на вкладке графиков
    plots_container = ctk.CTkFrame(plots_tab)
    plots_container.pack(fill="both", expand=True, padx=5, pady=5)

    # Верхний ряд: исходные данные + текущая особь
    top_row = ctk.CTkFrame(plots_container)
    top_row.pack(fill="x", pady=5)

    # Исходные данные
    app.knn_original_frame = ctk.CTkFrame(top_row, height=300)
    app.knn_original_frame.pack(side="left", fill="both", expand=True, padx=5)
    app.knn_original_frame.pack_propagate(False)
    ctk.CTkLabel(app.knn_original_frame, text="Исходные данные").pack()

    # Текущая особь - обучение
    app.knn_current_train_frame = ctk.CTkFrame(top_row, height=300)
    app.knn_current_train_frame.pack(side="left", fill="both", expand=True, padx=5)
    app.knn_current_train_frame.pack_propagate(False)
    ctk.CTkLabel(app.knn_current_train_frame, text="Текущая особь (обучение)").pack()

    # Текущая особь - тестирование
    app.knn_current_test_frame = ctk.CTkFrame(top_row, height=300)
    app.knn_current_test_frame.pack(side="left", fill="both", expand=True, padx=5)
    app.knn_current_test_frame.pack_propagate(False)
    ctk.CTkLabel(app.knn_current_test_frame, text="Текущая особь (тестирование)").pack()

    # Нижний ряд: лучшие параметры
    bottom_row = ctk.CTkFrame(plots_container)
    bottom_row.pack(fill="x", pady=5)

    # Лучшие параметры - обучение
    app.knn_best_train_frame = ctk.CTkFrame(bottom_row, height=300)
    app.knn_best_train_frame.pack(side="left", fill="both", expand=True, padx=5)
    app.knn_best_train_frame.pack_propagate(False)
    ctk.CTkLabel(app.knn_best_train_frame, text="Лучшие параметры (обучение)").pack()

    # Лучшие параметры - тестирование
    app.knn_best_test_frame = ctk.CTkFrame(bottom_row, height=300)
    app.knn_best_test_frame.pack(side="left", fill="both", expand=True, padx=5)
    app.knn_best_test_frame.pack_propagate(False)
    ctk.CTkLabel(app.knn_best_test_frame, text="Лучшие параметры (тестирование)").pack()

    # Лог на вкладке логов
    log_frame = ctk.CTkFrame(log_tab)
    log_frame.pack(fill="both", expand=True, padx=5, pady=5)

    app.knn_log_text = tk.Text(log_frame, font=('Courier', 10))
    app.knn_log_text.pack(fill="both", expand=True)

    scrollbar = tk.Scrollbar(log_frame, command=app.knn_log_text.yview)
    scrollbar.pack(side="right", fill='y')
    app.knn_log_text['yscrollcommand'] = scrollbar.set

    # Лучшие результаты на отдельной вкладке
    best_frame = ctk.CTkFrame(best_tab)
    best_frame.pack(fill="both", expand=True, padx=5, pady=5)

    # Лучшие по обучению
    train_best_frame = ctk.CTkFrame(best_frame)
    train_best_frame.pack(side="left", fill="both", expand=True, padx=5, pady=5)

    ctk.CTkLabel(train_best_frame, text="Лучшие по обучению", font=("Arial", 12, "bold")).pack()
    app.knn_best_train_text = tk.Text(train_best_frame, height=15, font=('Courier', 10))
    app.knn_best_train_text.pack(fill="both", expand=True, padx=5, pady=5)

    # Лучшие по тестированию
    test_best_frame = ctk.CTkFrame(best_frame)
    test_best_frame.pack(side="left", fill="both", expand=True, padx=5, pady=5)

    ctk.CTkLabel(test_best_frame, text="Лучшие по тестированию", font=("Arial", 12, "bold")).pack()
    app.knn_best_test_text = tk.Text(test_best_frame, height=15, font=('Courier', 10))
    app.knn_best_test_text.pack(fill="both", expand=True, padx=5, pady=5)