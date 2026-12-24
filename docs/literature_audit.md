# Аудит библиографии и обязательное чтение

Дата проверки: 21 декабря 2026 г.

## Записи, проверенные по первичным/официальным страницам в рамках этой проверки

| BibTeX key | Результат | Источник |
|---|---|---|
| `he2016deepresidual` | Название, авторы, CVPR 2016 и DOI 10.1109/CVPR.2016.90 подтверждены. | IEEE / arXiv:1512.03385 |
| `krizhevsky2009tinyimages` | Название, автор и технический отчёт University of Toronto, 2009 подтверждены. | Страница CIFAR-10 и PDF отчёта University of Toronto |
| `golatkar2019timematters` | Название, авторы и публикация NeurIPS 2019, том 32 подтверждены. | Официальная страница NeurIPS |
| `rice2020overfitting` | Название, авторы, ICML 2020 / PMLR 119, страницы 8093–8104 подтверждены. | Официальная страница PMLR |

## Записи из исходной библиографии, требующие отдельной проверки метаданных

Следующие записи уже присутствовали в исходном `references/references.bib`, но их полные метаданные не перепроверялись в рамках данной сессии. Не считать их подтверждёнными только на основании этого файла:

- `domingos2012useful`
- `zou2005elasticnet`
- `srivastava2014dropout`
- `goodfellow2016deeplearning`
- `zhang2017rethinking`
- `belkin2019biasvariance`
- `ioffe2015batchnorm`
- `zhang2018mixup`
- `muller2019labelsmoothing`

## Добавленные источники, непосредственно необходимые для MVP

1. **He et al. (2016), Deep Residual Learning for Image Recognition.** Первичный источник архитектуры ResNet. DOI: 10.1109/CVPR.2016.90; arXiv:1512.03385.
2. **Krizhevsky (2009), Learning Multiple Layers of Features from Tiny Images.** Технический отчёт, связанный с CIFAR-10.
3. **Golatkar, Achille & Soatto (2019), Time Matters in Regularizing Deep Networks.** Приоритетное чтение для понимания временного эффекта weight decay и data augmentation; официальная публикация NeurIPS 2019 описывает эксперименты с CIFAR-10, ResNet-18, weight decay и mixup.
4. **Rice, Wong & Kolter (2020), Overfitting in Adversarially Robust Deep Learning.** Дополнительный источник по early stopping, но его результаты относятся к adversarial training и не должны напрямую переноситься на стандартную классификацию.

## Приоритет чтения перед защитой

- Обязательно: Srivastava et al. (Dropout), Zhang et al. (Mixup), He et al. (ResNet), Golatkar et al. (временная динамика регуляризации).
- Методологический контекст: Goodfellow et al., Domingos.
- Для критического обсуждения обобщения: Zhang et al. (memorization), Belkin et al. (double descent).
- Ограниченно применимый источник: Zou & Hastie (Elastic Net); не описывать его как экспериментальное подтверждение эффекта L2 в CNN.
- Rice et al. — только как пример adversarial-режима, а не прямое доказательство для обычной классификации.

## Важное замечание о тематической уникальности

Научный руководитель сообщил, что исходная широкая тема пересекается с работой команды Zinchenko/Miroshnikov и предложил присоединиться к команде либо выбрать явно отличный угол исследования. Три конкретных варианта из комментария в таблице практики здесь не воспроизведены. Поэтому аудит улучшает источниковую базу, но **не подтверждает согласование индивидуального угла темы**. До отправки окончательной версии необходимо сверить формулировку с руководителем и командой.
