# Внешние литературные ориентиры: CIFAR-10 и ResNet-18

**Важно: это не результаты экспериментов Ибрагима и не результаты текущего репозитория.** Таблица собрана из опубликованных работ только как внешний контекст для обсуждения. Её нельзя выдавать за собственные измерения, подменять ею `results/metrics.csv` или использовать для ранжирования пяти методов в нашем протоколе.

## Опубликованные результаты, близкие по задаче

| Источник и эксперимент | Опубликованная метрика | Что можно заключить |
|---|---:|---|
| Zhang et al., *mixup: Beyond Empirical Risk Minimization* (2018), CIFAR-10, PreAct-ResNet-18 | Test error: 5.6% без Mixup; 4.2% с Mixup | В конкретном протоколе авторов Mixup снизил test error. Это PreAct-ResNet-18, 200 эпох, собственный протокол аугментации и weight decay; не совпадает с текущим экспериментом. |
| Zou et al., *The Benefits of Mixup for Feature Learning* (2023), CIFAR-10, ResNet-18 | Test accuracy: 94.41% Standard; 95.67% Mixup; 95.91% Mixup + early stopping (150) | В статье Mixup и выбранная авторами точка early stopping улучшили accuracy в их конфигурации. Не является прямым сравнением مع إعدادات هذا المشروع. |
| Golatkar et al., *Time Matters in Regularizing Deep Networks* (NeurIPS 2019), ResNet-18/CIFAR-10 | دراسة تجريبية لديناميكية weight decay وdata augmentation؛ النتائج تعتمد على توقيت تطبيق التنظيم | يدعم أهمية توقيت التنظيم، لكنه لا يقدم جدولاً مطابقاً لمصفوفة الطرق الخمس هنا. |
| ICLR 2025, تجارب ResNet-18 على CIFAR-10 | Test error: 8.40 ± 0.58% مع ERM + weight decay؛ 5.90 ± 0.21% مع ERM + weight decay + Mixup (متوسط ± انحراف معياري عبر 5 تشغيلات) | دليل منشور على إعداد المؤلفين فقط؛ لا يجوز نقله كأنه نتيجة تشغيلنا. |

## لماذا لا نملأ Dropout وEarly Stopping وL2 بأرقام من أوراق مختلفة؟

لا توجد في المصادر المذكورة مقارنة واحدة تستخدم بالضبط تقسيم البيانات، وبنية ResNet-18 المعدلة لـ32×32، و50 حقبة، وSGD/Nesterov، وCosineAnnealingLR، والبذور 42/43/44 نفسها. دمج أرقام من بروتوكولات مختلفة في جدول واحد سيعطي مقارنة مضللة. كما أن نتائج Dropout وEarly Stopping وL2 تتغير مع معدل dropout، ومعامل weight decay، وpatience، والأوجمنتेशन وبقية الإعدادات.

## الحالة الصحيحة لمشروعنا

- نتائجنا المقاسة حتى الآن: smoke test لمدة حقبتين وبذرة واحدة (42)، كما هو موثق في `docs/results.md` و`results/pilot_smoke_test.csv`.
- هذه النتائج أولية، ولا تمثل التجارب النهائية.
- المصفوفة الكاملة والتقييم النهائي على test split لم يكتملَا بعد.
- يجب أن تبقى النتائج المنشورة في قسم نتائج المشروع منفصلة بوضوح عن هذا الملف المرجعي.

## المصادر

1. Zhang et al. (2018), *mixup: Beyond Empirical Risk Minimization*, arXiv:1710.09412. https://arxiv.org/abs/1710.09412
2. Zou et al. (2023), *The Benefits of Mixup for Feature Learning*, Proceedings of Machine Learning Research. https://proceedings.mlr.press/v202/zou23a.html
3. Golatkar et al. (2019), *Time Matters in Regularizing Deep Networks*, NeurIPS 2019. https://proceedings.neurips.cc/paper/2019/hash/87784eca6b0dea1dff92478fb786b401-Abstract.html
4. ICLR 2025 paper, ResNet-18 CIFAR-10 results, Appendix C.3.1. https://proceedings.iclr.cc/paper_files/paper/2025/file/83134e784cc1dd9584aeee20e96c2bf1-Paper-Conference.pdf

**Правило отчётности:** в защите можно сказать: «В литературе опубликованы такие ориентиры; собственная полная матрица экспериментов пока не завершена». Нельзя говорить, что эти значения получены в нашем запуске.
