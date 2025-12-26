# コーディング規約

## 1. 基本原則

- 可読性を最優先
- DRY（Don't Repeat Yourself）
- KISS（Keep It Simple, Stupid）
- YAGNI（You Aren't Gonna Need It）

## 2. Python規約

### 2.1 スタイル
- PEP 8に準拠
- 行の最大長: 100文字
- インデント: スペース4つ
- 末尾の空白禁止

### 2.2 命名規約
- クラス: PascalCase（例: UserService）
- 関数・変数: snake_case（例: get_user_by_id）
- 定数: UPPER_SNAKE_CASE（例: MAX_RETRY_COUNT）
- プライベート: 先頭にアンダースコア（例: _internal_method）

### 2.3 型ヒント
- すべての関数に型ヒントを記述
- 複雑な型はTypeAliasを使用
- Optional, Union, list, dictなどを活用

```python
def get_user(user_id: int) -> User | None:
    ...
```

### 2.4 docstring
- すべての公開関数・クラスにdocstringを記述
- Google形式を採用

```python
def calculate_total(items: list[Item]) -> float:
    """商品の合計金額を計算する。

    Args:
        items: 商品のリスト

    Returns:
        合計金額

    Raises:
        ValueError: itemsが空の場合
    """
```

## 3. Git規約

### 3.1 ブランチ名
- feature/機能名
- bugfix/バグ名
- hotfix/緊急修正名

### 3.2 コミットメッセージ
- Conventional Commitsに準拠
- feat: 新機能
- fix: バグ修正
- docs: ドキュメント
- refactor: リファクタリング

## 4. テスト

- すべての新機能にテストを記述
- カバレッジ目標: 80%以上
- テスト名は日本語で意図を明確に
