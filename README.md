# ML11

КОД МОДЕЛИ <br>

<br>

```
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ========== 1. ОСНОВНАЯ МОДЕЛЬ ==========
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout2d(0.5)
        self.fc1 = nn.Linear(1600, 128)  
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)  
        x = F.relu(x)
        x = F.max_pool2d(x, 2)  
        x = self.conv2(x)  
        x = F.relu(x)
        x = F.max_pool2d(x, 2)  
        x = self.dropout1(x)
        x = torch.flatten(x, 1)  
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

# ========== 2. ADVERSARIAL TRAINING ==========
class AdversarialTraining:
    def __init__(self, model, epsilon=0.3):
        self.model = model
        self.epsilon = epsilon

    def fgsm_attack(self, image, data_grad):
        sign_data_grad = data_grad.sign()
        perturbed_image = image + self.epsilon * sign_data_grad
        perturbed_image = torch.clamp(perturbed_image, 0, 1)
        return perturbed_image

    def train_step(self, data, target, optimizer, loss_fn):
        
        self.model.train()
        optimizer.zero_grad()
        
        # Обычное обучение
        output = self.model(data)
        loss = loss_fn(output, target)
        
        # Создаем adversarial пример
        data.requires_grad = True
        output_adv = self.model(data)
        loss_adv = loss_fn(output_adv, target)
        loss_adv.backward()
        
        data_grad = data.grad.data
        adv_data = self.fgsm_attack(data, data_grad)
        
        # Обучение на adversarial примере
        adv_output = self.model(adv_data.detach())
        adv_loss = loss_fn(adv_output, target)
        
        # Комбинированная loss
        total_loss = loss + 0.5 * adv_loss
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        return total_loss.item()

# ========== 3. INPUT VALIDATION ==========
class InputValidator:
    def __init__(self):
        self.scaler = StandardScaler()
        self.anomaly_detector = OneClassSVM(nu=0.1, kernel="rbf", gamma=0.1)
        self.is_fitted = False

    def validate_input(self, image_tensor):
        
        try:
            checks = {
                'is_tensor': isinstance(image_tensor, torch.Tensor),
                'has_correct_shape': len(image_tensor.shape) == 4,
                'not_nan': not torch.isnan(image_tensor).any(),
                'not_inf': not torch.isinf(image_tensor).any()
            }
            
            # Если базовые проверки не прошли
            if not all(checks.values()):
                return False
            
            # ДОПОЛНИТЕЛЬНО: проверка через OneClassSVM если он обучен
            if self.is_fitted:
                # Преобразуем в 2D массив для OneClassSVM
                flattened = image_tensor.detach().view(image_tensor.shape[0], -1).numpy()
                
                # Предсказываем (1 = нормальный, -1 = аномалия)
                predictions = self.anomaly_detector.predict(flattened)
                
                # Если есть аномалии
                if (predictions == -1).any():
                    print("  OneClassSVM обнаружил аномалию!")
                    return False
            
            return True
            
        except Exception as e:
            print(f"   Ошибка валидации: {e}")
            return False

    def sanitize_input(self, image_tensor):
        
        # 1. Обрезаем значения
        sanitized = torch.clamp(image_tensor, 0, 1)
    
        # 2. Применяем фильтр Гаусса для сглаживания (удаляет шум)
        if len(sanitized.shape) == 4:  # [batch, channels, height, width]
            # Создаем гауссово ядро
            kernel_size = 3
            sigma = 1.0
        
            # Простой Gaussian blur через average pooling
            sanitized = F.avg_pool2d(sanitized, kernel_size=3, stride=1, padding=1)
            sanitized = F.avg_pool2d(sanitized, kernel_size=3, stride=1, padding=1)
    
        # 3. Нормализуем
        sanitized = (sanitized - sanitized.min()) / (sanitized.max() - sanitized.min() + 1e-8)
    
        return sanitized


    def fit_anomaly_detector(self, normal_data):
        flattened = normal_data.view(normal_data.shape[0], -1).numpy()
        self.anomaly_detector.fit(flattened)
        self.is_fitted = True


# ========== 4. ANOMALY DETECTION ==========
class AnomalyDetector:
    def __init__(self, model, threshold=0.3):
        self.model = model
        self.threshold = threshold
        self.confidence_history = []

    def detect(self, input_data):
        with torch.no_grad():
            output = self.model(input_data)
            probabilities = torch.exp(output)
            confidence, _ = torch.max(probabilities, dim=1)
        
        low_confidence_mask = confidence < self.threshold
        self.confidence_history.extend(confidence.numpy())
        return low_confidence_mask, confidence

# ========== 5. ENSEMBLE METHODS ==========
class RobustEnsemble:
    def __init__(self, num_models=3):  
        self.models = [SimpleCNN() for _ in range(num_models)]
    
    def train(self, train_loader, epochs=10): 
        for i, model in enumerate(self.models):
            print(f"   Обучение модели {i+1}/{len(self.models)}...")
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            adv_trainer = AdversarialTraining(model)
            
            for epoch in range(epochs):
                total_loss = 0
                batch_count = 0
                for data, target in train_loader:
                    loss = adv_trainer.train_step(data, target, optimizer, F.nll_loss)
                    total_loss += loss
                    batch_count += 1
                
                avg_loss = total_loss / batch_count if batch_count > 0 else 0
                print(f"     Эпоха {epoch+1}, Loss: {avg_loss:.4f}")
    
    def predict(self, x):
        predictions = []
        confidences = []
        
        for model in self.models:
            with torch.no_grad():
                output = model(x)
                prob = torch.exp(output)  # получаем вероятности
                confidence, pred = torch.max(prob, dim=1)
                predictions.append(pred)
                confidences.append(confidence)
        
        # Взвешенное голосование по confidence
        predictions = torch.stack(predictions, dim=1)  # [batch, models]
        confidences = torch.stack(confidences, dim=1)  # [batch, models]
        
        # Для каждого примера выбираем предсказание с наибольшей уверенностью
        final_pred = []
        for i in range(x.size(0)):
            model_idx = torch.argmax(confidences[i]).item()
            final_pred.append(predictions[i, model_idx].item())
        
        return torch.tensor(final_pred, device=x.device)

# ========== 6. МОНИТОРИНГ ==========
class ModelMonitor:
    def __init__(self):
        self.confidence_scores = []
        self.anomalies_detected = 0
    
    def log_prediction(self, confidence, is_anomaly=False):
        self.confidence_scores.append(confidence)
        if is_anomaly:
            self.anomalies_detected += 1
    
    def generate_report(self):
        if not self.confidence_scores:
            return "Нет данных"
        
        conf_array = np.array(self.confidence_scores)
        report = f"""
        === ОТЧЕТ МОНИТОРИНГА ===
        Всего предсказаний: {len(self.confidence_scores)}
        Аномалий: {self.anomalies_detected}
        Средняя уверенность: {np.mean(conf_array):.3f}
        Подозрительных (<0.3): {np.sum(conf_array < 0.3)}
        """
        return report

# ========== 7. ГЛАВНАЯ ФУНКЦИЯ ==========
def main():
    global model

    print("Запуск системы защиты ML модели...")
    
    # Упрощенные данные
    transform = transforms.ToTensor()
    
    train_dataset = datasets.MNIST('../data', train=True, download=True, transform=transform)
    train_dataset = torch.utils.data.Subset(train_dataset, range(10000))  # меньше данных
    
    test_dataset = datasets.MNIST('../data', train=False, transform=transform)
    test_dataset = torch.utils.data.Subset(test_dataset, range(200))
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Инициализация
    print("1. Инициализация...")
    model = SimpleCNN()
    validator = InputValidator()
    detector = AnomalyDetector(model)
    monitor = ModelMonitor()


    # Обучаем OneClassSVM на нормальных данных
    print("   Обучение OneClassSVM детектора аномалий...")
    normal_samples = []
    for data, _ in train_loader:
        normal_samples.append(data)
        if len(normal_samples) > 10:  # берем 10 батчей нормальных данных
            break
    
    if normal_samples:
        normal_data = torch.cat(normal_samples)
        validator.fit_anomaly_detector(normal_data)
        print(f"   OneClassSVM обучен на {normal_data.shape[0]} примерах")



    # Обучение
    print("2. Adversarial training...")
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    adv_trainer = AdversarialTraining(model)
    
    for epoch in range(3):
        for data, target in train_loader:
            adv_trainer.train_step(data, target, optimizer, F.nll_loss)
    
    # Тестирование
    print("3. Тестирование защиты...")
    model.eval()
    correct = 0
    total = 0
    
    for data, target in test_loader:
        if not validator.validate_input(data):
            data = validator.sanitize_input(data)
        
        anomaly_mask, confidence = detector.detect(data)
        
        with torch.no_grad():
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
        
        for i in range(len(confidence)):
            monitor.log_prediction(confidence[i].item(), anomaly_mask[i].item())
    
    accuracy = 100. * correct / total
    
    print(f"\nТочность: {accuracy:.2f}%")
    print(monitor.generate_report())
    
    # Ансамбль
    print("\n4. Создание ансамбля...")
    ensemble = RobustEnsemble(num_models=4)
    ensemble.train(train_loader, epochs=5)
    
    # Тестирование ансамбля
    print("   Тестирование ансамбля...")
    ensemble_correct = 0
    ensemble_total = 0
    
    for data, target in test_loader:
        if not validator.validate_input(data):
            data = validator.sanitize_input(data)
        
        pred = ensemble.predict(data)
        ensemble_correct += pred.eq(target).sum().item()
        ensemble_total += target.size(0)
    
    ensemble_accuracy = 100. * ensemble_correct / ensemble_total
    print(f"   Точность ансамбля: {ensemble_accuracy:.2f}%")
    print(f"   Улучшение над одной моделью: {ensemble_accuracy - accuracy:.2f}%")

    print("\n=== СИСТЕМА ЗАЩИТЫ НАСТРОЕНА ===")
    print("1.  Adversarial training")
    print("2.  Input validation")
    print("3.  Anomaly detection")
    print("4.  Ensemble methods")
    print("5.  Мониторинг confidence scores")
    print("6.  Детекция adversarial examples")

     # ========== СОХРАНЯЕМ ВСЁ! ==========
    print("\n Сохранение всей системы защиты...")
    
    # 1. Модель
    torch.save(model.state_dict(), 'trained_model.pth')
    print("    Модель: trained_model.pth")
    
    # 2. Валидатор (обученный OneClassSVM)
    with open('validator.pkl', 'wb') as f:
        pickle.dump(validator.anomaly_detector, f)
    print("    Валидатор: validator.pkl")
    
    # 3. Порог детектора
    with open('detector_threshold.pkl', 'wb') as f:
        pickle.dump(detector.threshold, f)
    print("    Порог детектора: detector_threshold.pkl")
    

if __name__ == "__main__":
    main()
```
<br>

<br>

ЗАПУСК <br>

<br>

```
Запуск системы защиты ML модели...
1. Инициализация...
   Обучение OneClassSVM детектора аномалий...
   OneClassSVM обучен на 512 примерах
2. Adversarial training...
3. Тестирование защиты...
  OneClassSVM обнаружил аномалию!
  OneClassSVM обнаружил аномалию!
  OneClassSVM обнаружил аномалию!
  OneClassSVM обнаружил аномалию!
  OneClassSVM обнаружил аномалию!
  OneClassSVM обнаружил аномалию!
  OneClassSVM обнаружил аномалию!

Точность: 96.50%

        === ОТЧЕТ МОНИТОРИНГА ===
        Всего предсказаний: 200
        Аномалий: 2
        Средняя уверенность: 0.898
        Подозрительных (<0.3): 2


4. Создание ансамбля...
   Обучение модели 1/4...
     Эпоха 1, Loss: 1.5764
     Эпоха 2, Loss: 0.8169
     Эпоха 3, Loss: 0.6608
     Эпоха 4, Loss: 0.5600
     Эпоха 5, Loss: 0.4922
   Обучение модели 2/4...
     Эпоха 1, Loss: 1.4958
     Эпоха 2, Loss: 0.7963
     Эпоха 3, Loss: 0.6418
     Эпоха 4, Loss: 0.5535
     Эпоха 5, Loss: 0.5008
   Обучение модели 3/4...
     Эпоха 1, Loss: 1.5695
     Эпоха 2, Loss: 0.8226
     Эпоха 3, Loss: 0.6449
     Эпоха 4, Loss: 0.5535
     Эпоха 5, Loss: 0.4911
   Обучение модели 4/4...
     Эпоха 1, Loss: 1.4806
     Эпоха 2, Loss: 0.7548
     Эпоха 3, Loss: 0.6102
     Эпоха 4, Loss: 0.5149
     Эпоха 5, Loss: 0.4410
   Тестирование ансамбля...
  OneClassSVM обнаружил аномалию!
  OneClassSVM обнаружил аномалию!
  OneClassSVM обнаружил аномалию!
  OneClassSVM обнаружил аномалию!
  OneClassSVM обнаружил аномалию!
  OneClassSVM обнаружил аномалию!
  OneClassSVM обнаружил аномалию!
   Точность ансамбля: 96.50%
   Улучшение над одной моделью: 0.00%

```
<br>

<br>

<br>

ПОПРОБОВАЛ ЗАКИНУТЬ АТАКУ (добавил шум на фотки) <br>

<br>

```
ТЕСТИРОВАНИЕ АТАКОЙ

ЗАГРУЗКА ОБУЧЕННОЙ СИСТЕМЫ...
    Модель загружена из trained_model.pth
    Загружен обученный OneClassSVM

1. Поиск примера...
   Найдена цифра 7 (уверенность: 1.000)

2. Оригинальное предсказание: 7 (уверенность: 1.000)

3. Применяем СИЛЬНУЮ атаку (epsilon=0.4)...
   После атаки: 7 (уверенность: 0.425)
     Даже сильная атака не сработала!

4. Применяем защиту...
  OneClassSVM обнаружил аномалию!
   OneClassSVM: ОБНАРУЖИЛ атаку
   Применяем очистку...
   После очистки: 7 (уверенность: 0.355)
    ЗАЩИТА СРАБОТАЛА! Вернула 7 -> 7

5. Визуализация...
   Изображение сохранено: 'strong_attack_demo.png'
ИТОГ:
1. Adversarial training: ОЧЕНЬ эффективно
2. OneClassSVM: обнаружил атаку
3. Sanitization: восстановил
4. Загрузка системы:  Вся система загружена из файлов
```


<img width="1899" height="485" alt="image" src="https://github.com/user-attachments/assets/ee0c9ac5-80ef-4bfd-bd19-3800915f5dfc" />

















