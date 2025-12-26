# データモデル

## 1. エンティティ関係図

```
User (1) ----< Order >---- (N) Product
  |                            |
  |                            |
  v                            v
UserProfile                 Category
```

## 2. 主要エンティティ

### 2.1 User（ユーザー）

| カラム | 型 | 説明 |
|--------|-----|------|
| id | UUID | 主キー |
| email | VARCHAR(255) | メールアドレス（一意） |
| password_hash | VARCHAR(255) | パスワードハッシュ |
| status | ENUM | active, inactive, suspended |
| created_at | TIMESTAMP | 作成日時 |
| updated_at | TIMESTAMP | 更新日時 |

### 2.2 Order（注文）

| カラム | 型 | 説明 |
|--------|-----|------|
| id | UUID | 主キー |
| user_id | UUID | ユーザーID（外部キー） |
| status | ENUM | pending, paid, shipped, delivered, cancelled |
| total_amount | DECIMAL(10,2) | 合計金額 |
| ordered_at | TIMESTAMP | 注文日時 |

### 2.3 Product（商品）

| カラム | 型 | 説明 |
|--------|-----|------|
| id | UUID | 主キー |
| name | VARCHAR(255) | 商品名 |
| description | TEXT | 商品説明 |
| price | DECIMAL(10,2) | 価格 |
| stock | INTEGER | 在庫数 |
| category_id | UUID | カテゴリID（外部キー） |

## 3. 設計原則

- 正規化は第三正規形まで
- パフォーマンスのために適度な非正規化
- ソフトデリートの採用（deleted_atカラム）
- 監査カラム（created_at, updated_at, created_by, updated_by）

## 4. インデックス戦略

- すべての外部キーにインデックス
- 検索頻度の高いカラムにインデックス
- 複合インデックスは選択性の高いカラムを先頭に

## 5. マイグレーション

- すべてのスキーマ変更はマイグレーションファイルとして管理
- 本番環境へのマイグレーションは十分なテスト後に実施
- ロールバック可能な状態を維持
