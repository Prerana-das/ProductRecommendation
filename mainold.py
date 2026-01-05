import pandas as pd
import ast
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import coo_matrix
import implicit
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares


# File paths
customer_data_path = "/Users/prerana/PycharmProjects/ecomerce_recommendation/customer_data_collection.csv"
product_data_path = "/Users/prerana/PycharmProjects/ecomerce_recommendation/product_recommendation_data.csv"

# Load the datasets
customer_df = pd.read_csv(customer_data_path)
product_df = pd.read_csv(product_data_path)

# Display basic info
print("Customer Data:")
print(customer_df.head())

print("\nProduct Data:")
print(product_df.head())

# Check for missing values
print("\nMissing Values in Customer Data:")
print(customer_df.isnull().sum())

print("\nMissing Values in Product Data:")
print(product_df.isnull().sum())

# Check for duplicate rows
print("\nDuplicate rows in Customer Data:", customer_df.duplicated().sum())
print("Duplicate rows in Product Data:", product_df.duplicated().sum())

# Display column names
print("\nCustomer Columns:", customer_df.columns.tolist())
print("Product Columns:", product_df.columns.tolist())

# clearning ------------------
# Drop unnecessary unnamed columns
# customer_df.drop(columns=['Unnamed: 10'], inplace=True, errors='ignore')
# product_df.drop(columns=['Unnamed: 13', 'Unnamed: 14'], inplace=True, errors='ignore')
#
# # Confirm the cleaning
# print("\n Columns after cleanup:")
# print("Customer Data Columns:", customer_df.columns.tolist())
# print("Product Data Columns:", product_df.columns.tolist())
#
# # Final check for missing values
# print("\nMissing Values After Cleanup:")
# print("Customer Data:\n", customer_df.isnull().sum())
# print("\nProduct Data:\n", product_df.isnull().sum())
#
# # Save cleaned versions
# customer_df.to_csv("cleaned_customer_data.csv", index=False)
# product_df.to_csv("cleaned_product_data.csv", index=False)
# print("\n Saved Cleaned datasets successfully!")

customer_df = pd.read_csv("cleaned_customer_data.csv")
product_df = pd.read_csv("cleaned_product_data.csv")

print("Customer Data Loaded:", customer_df.shape)
print("Product Data Loaded:", product_df.shape)

# User Product Interaction Table
customer_df['Purchase_History'] = customer_df['Purchase_History'].astype(str)
customer_df['Browsing_History'] = customer_df['Browsing_History'].astype(str)

product_name_to_id = dict(zip(product_df['Subcategory'].str.lower(), product_df['Product_ID']))
fixed_interactions = []

for _, row in customer_df.iterrows():
    customer = row["Customer_ID"]

    try:
        items = ast.literal_eval(row["Purchase_History"])
    except:
        items = [row["Purchase_History"]]

    for item in items:
        key = item.strip().lower()

        if key in product_name_to_id:
            fixed_interactions.append({
                "Customer_ID": customer,
                "Product_ID": product_name_to_id[key],
                "Interaction": 1
            })
        else:
            print("⚠️ Unmatched product:", item)

interaction_df = pd.DataFrame(fixed_interactions)
print(interaction_df.head())
print("Total interactions mapped:", len(interaction_df))

merged_df = interaction_df.merge(product_df, on='Product_ID', how='left')
print(product_df[['Product_ID','Category','Subcategory']].head(20))

# search missing data
all_purchased = set([item for sublist in customer_df['Purchase_History'].apply(ast.literal_eval) for item in sublist])
known_products = set(product_df['Subcategory'])
missing = all_purchased - known_products
print('missing')
print(missing)

product_name_to_id = dict(zip(product_df['Subcategory'], product_df['Product_ID']))
print(product_name_to_id)

interaction_df['Product_ID'] = interaction_df['Product_ID'].astype('category')
interaction_df['Customer_ID'] = interaction_df['Customer_ID'].astype('category')

# user_encoder = LabelEncoder()
# product_encoder = LabelEncoder()
# interaction_df['user_id'] = user_encoder.fit_transform(interaction_df['Customer_ID'])
# interaction_df['item_id'] = product_encoder.fit_transform(interaction_df['Product_ID'])
#
# print(interaction_df['Product_ID'].unique()[:30])
# print(interaction_df.head())
# print(interaction_df.shape)

# 1. Fit encoders ONCE
user_encoder = LabelEncoder()
product_encoder = LabelEncoder()

interaction_df['user_id'] = user_encoder.fit_transform(interaction_df['Customer_ID'])
interaction_df['item_id'] = product_encoder.fit_transform(interaction_df['Product_ID'])

num_users = interaction_df['user_id'].nunique()
num_items = interaction_df['item_id'].nunique()
print("Num users:", num_users, "Num items:", num_items)

# 2. Build user-item matrix
user_item_matrix = csr_matrix(
    (interaction_df['Interaction'],
     (interaction_df['user_id'], interaction_df['item_id'])),
    shape=(num_users, num_items)
)

item_user_matrix = user_item_matrix.T.tocsr()

# 3. Train ALS
model = AlternatingLeastSquares(factors=20, regularization=0.1, iterations=20)
model.fit(item_user_matrix)

# 4. Recommend
user_idx = 0
recommended_items, scores = model.recommend(user_idx, user_item_matrix[user_idx], N=5)

print("Raw recommended:", recommended_items)

# 5. Correct decoding
for item_idx, score in zip(recommended_items, scores):
    product_id = product_encoder.inverse_transform([item_idx])[0]
    print(product_id, score)
