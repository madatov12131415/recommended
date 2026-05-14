import torch
import torch.nn as nn
import torch.optim as optim

# Параметры
NUM_USERS = 100
NUM_ITEMS = 50
EMBEDDING_DIM = 16
NUM_SAMPLES = 1000
EPOCHS = 10
LEARNING_RATE = 0.01


class Recommender(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

    def forward(self, users, items):
        user_vec = self.user_embedding(users)
        item_vec = self.item_embedding(items)
        return (user_vec * item_vec).sum(dim=1)


def main():
    torch.manual_seed(42)

    # Генерация учебных данных
    users = torch.randint(0, NUM_USERS, (NUM_SAMPLES,))
    items = torch.randint(0, NUM_ITEMS, (NUM_SAMPLES,))
    ratings = torch.rand(NUM_SAMPLES) * 5.0  # оценки от 0 до 5

    # Создание модели
    model = Recommender(NUM_USERS, NUM_ITEMS, EMBEDDING_DIM)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Обучение
    print("Начало обучения...")
    for epoch in range(EPOCHS):
        predictions = model(users, items)
        loss = criterion(predictions, ratings)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch + 1}/{EPOCHS}, Loss: {loss.item():.4f}")

    print("\nОбучение завершено.")

    # Генерация рекомендаций для пользователя 0
    target_user = 0
    all_items = torch.arange(NUM_ITEMS)
    user_tensor = torch.full((NUM_ITEMS,), target_user, dtype=torch.long)

    with torch.no_grad():
        scores = model(user_tensor, all_items)

    top_k = 5
    top_items = torch.topk(scores, top_k).indices.tolist()

    print(f"Топ-{top_k} рекомендаций для пользователя {target_user}: {top_items}")


if __name__ == "__main__":
    main()
