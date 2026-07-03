import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import pandas as pd
import numpy as np
from scipy.spatial.distance import minkowski
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from scipy.stats import norm

# Đọc dữ liệu
df = pd.read_csv('tiki_products_fashion.csv')

# Chuyển đổi kiểu dữ liệu
df['price'] = pd.to_numeric(df['price'], errors='coerce')
df['rating_average'] = pd.to_numeric(df['rating_average'], errors='coerce')
df['review_count'] = pd.to_numeric(df['review_count'], errors='coerce')

class ProductApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Hệ Thống Quản Lý Sản Phẩm Fashion Tiki")
        self.root.geometry("1520x900")
        
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.create_search_tab()
        self.create_price_tab()
        self.create_error_tab()
        self.create_ml_tab()
        self.create_stats_tab()
    
    def create_search_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="🔎 Tìm Kiếm Sản Phẩm")
        
        # Phần input
        input_frame = ttk.Frame(tab)
        input_frame.grid(row=0, column=0, columnspan=6, sticky='ew', padx=8, pady=8)
        
        ttk.Label(input_frame, text="Brand:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
        self.brand_entry = ttk.Entry(input_frame, width=25)
        self.brand_entry.grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(input_frame, text="Tên sản phẩm:").grid(row=0, column=2, padx=5, pady=5, sticky='w')
        self.name_entry = ttk.Entry(input_frame, width=35)
        self.name_entry.grid(row=0, column=3, padx=5, pady=5)
        
        ttk.Label(input_frame, text="Category:").grid(row=1, column=0, padx=5, pady=5, sticky='w')
        categories = [""] + sorted(df['category'].dropna().unique().tolist())
        self.cat_combo = ttk.Combobox(input_frame, values=categories, width=23)
        self.cat_combo.grid(row=1, column=1, padx=5, pady=5)
        
        ttk.Label(input_frame, text="Giá từ:").grid(row=1, column=2, padx=5, pady=5, sticky='w')
        self.price_from = ttk.Entry(input_frame, width=12)
        self.price_from.grid(row=1, column=3, padx=5, pady=5, sticky='w')
        
        ttk.Label(input_frame, text="đến:").grid(row=1, column=4, padx=2, pady=5, sticky='w')
        self.price_to = ttk.Entry(input_frame, width=12)
        self.price_to.grid(row=1, column=5, padx=5, pady=5, sticky='w')
        
        ttk.Label(input_frame, text="Đánh giá ≥:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
        self.rating_from = ttk.Combobox(input_frame, values=["", "3.0", "3.5", "4.0", "4.5"], width=10)
        self.rating_from.grid(row=2, column=1, padx=5, pady=5, sticky='w')
        
        ttk.Button(input_frame, text="🔍 Tìm Kiếm", command=self.search_products).grid(row=3, column=0, columnspan=6, pady=10)
        
        # Phần hiển thị kết quả chiếm toàn bộ chiều cao còn lại
        self.result_text = scrolledtext.ScrolledText(tab, height=35, font=("Consolas", 12))
        self.result_text.grid(row=1, column=0, columnspan=6, padx=8, pady=5, sticky='nsew')
        
        # Cho phép co giãn
        tab.rowconfigure(1, weight=1)
        tab.columnconfigure(0, weight=1)
    
    def search_products(self):
        filtered = df.copy()
        
        brand = self.brand_entry.get().strip()
        name = self.name_entry.get().strip()
        cat = self.cat_combo.get().strip()
        
        try:
            p_from = float(self.price_from.get().strip()) if self.price_from.get().strip() else 0
            p_to = float(self.price_to.get().strip()) if self.price_to.get().strip() else 999999999
        except:
            p_from, p_to = 0, 999999999
        
        try:
            r_min = float(self.rating_from.get().strip()) if self.rating_from.get().strip() else 0
        except:
            r_min = 0
        
        if brand:
            filtered = filtered[filtered['brand'].astype(str).str.contains(brand, case=False, na=False)]
        if name:
            filtered = filtered[filtered['name'].astype(str).str.contains(name, case=False, na=False)]
        if cat:
            filtered = filtered[filtered['category'] == cat]
        if p_from > 0 or p_to < 999999999:
            filtered = filtered[(filtered['price'] >= p_from) & (filtered['price'] <= p_to)]
        if r_min > 0:
            filtered = filtered[filtered['rating_average'] >= r_min]
        
        cols = ['name', 'brand', 'price', 'category', 'rating_average']
        result = filtered.head(50)[cols].copy()
        
        result['price'] = result['price'].apply(lambda x: f"{x:,.0f} ₫" if pd.notna(x) else "N/A")
        result['rating_average'] = result['rating_average'].apply(lambda x: f"{x:.1f} ⭐" if pd.notna(x) else "N/A")
        
        result.columns = ['Tên Sản Phẩm', 'Nhãn Hiệu', 'Giá', 'Loại Sản Phẩm', 'Đánh Giá Trung Bình']
        
        self.result_text.delete(1.0, tk.END)
        
        if len(result) == 0:
            self.result_text.insert(tk.END, "Không tìm thấy sản phẩm nào phù hợp!")
            return
        
        header = "═"*180 + "\n"
        header += f"{'STT':<4} │ {'Tên Sản Phẩm':<62} │ {'Nhãn Hiệu':<22} │ {'Giá':<16} │ {'Loại Sản Phẩm':<25} │ {'Đánh Giá TB':<15}\n"
        header += "═"*180 + "\n"
        
        output = header
        for i, row in enumerate(result.itertuples(), 1):
            name = str(row[1])[:59] + "..." if len(str(row[1])) > 59 else str(row[1])
            line = f"{i:<4} │ {name:<62} │ {str(row[2]):<22} │ {str(row[3]):<16} │ {str(row[4]):<25} │ {str(row[5]):<15}\n"
            output += line
            output += "─"*180 + "\n"
        
        self.result_text.insert(tk.END, output)
    
    # ==================== Các tab khác ====================
    def create_error_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="📉 Phân Tích Sai Số")
        ttk.Button(tab, text="Hiển thị Top 15 Sai Số Cao Nhất", command=self.show_error_table).pack(pady=20)
    
    def show_error_table(self):
        temp = df[(df['price'] >= 10000) & (df['price'] <= 10000000)].copy()
        brand_counts = temp['brand'].value_counts()
        valid_brands = brand_counts[brand_counts >= 3].index
        temp_df = temp[temp['brand'].isin(valid_brands)].copy()
        
        temp_df['median_brand_price'] = temp_df.groupby('brand')['price'].transform('median')
        temp_df['error'] = abs(temp_df['price'] - temp_df['median_brand_price']).round(0)
        temp_df['minkowski_error'] = [round(minkowski([p], [med], p=2), 0) 
                                     for p, med in zip(temp_df['price'], temp_df['median_brand_price'])]
        
        top15 = temp_df[['name', 'brand', 'price', 'median_brand_price', 'error', 'minkowski_error']]\
                .sort_values('minkowski_error', ascending=False).head(15)
        
        output = "=== TOP 15 SẢN PHẨM CÓ SAI SỐ CAO NHẤT ===\n\n"
        output += f"{'STT':<4}{'Tên Sản Phẩm':<80}{'Brand':<25}{'Giá':<12}{'Median':<12}{'Sai Số':<10}\n"
        output += "-" * 150 + "\n"
        
        for i, row in enumerate(top15.itertuples(), 1):
            name = str(row.name)[:75] + "..." if len(str(row.name)) > 75 else str(row.name)
            output += f"{i:<4}{name:<80}{str(row.brand):<25}{row.price:<12,}{row.median_brand_price:<12,}{row.minkowski_error:<10,}\n"
        
        win = tk.Toplevel(self.root)
        win.title("Top 15 Sai Số Cao Nhất")
        win.geometry("1400x700")
        text = scrolledtext.ScrolledText(win, font=("Consolas", 10))
        text.pack(fill='both', expand=True, padx=10, pady=10)
        text.insert(tk.END, output)
        text.config(state='disabled')
    
    def create_price_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="📊 Phân Bố Giá")
        ttk.Button(tab, text="Hiển thị Biểu đồ Phân bố Giá", command=self.show_price_distribution).pack(pady=20)
    
    def show_price_distribution(self):
        price_data = df['price'].dropna()
        price_data = price_data[price_data > 0]
        price_data = price_data[price_data <= 5000000]
        
        plt.figure(figsize=(12, 7))
        plt.hist(price_data, bins=60, color='#FF6B6B', edgecolor='black', alpha=0.85)
        plt.title('Phân Bố Giá Sản Phẩm Thời Trang', fontsize=16, fontweight='bold')
        plt.xlabel('Giá (VND)', fontsize=12)
        plt.ylabel('Số lượng sản phẩm', fontsize=12)
        plt.grid(True, alpha=0.3, linestyle='--')
        
        stats_text = f"""Số sản phẩm: {len(price_data):,}
Giá trung bình: {price_data.mean():,.0f} ₫
Giá thấp nhất: {price_data.min():,.0f} ₫
Giá cao nhất: {price_data.max():,.0f} ₫"""
        
        plt.text(0.95, 0.95, stats_text, transform=plt.gca().transAxes,
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))
        plt.tight_layout()
        plt.show()
    
    def create_ml_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="🤖 Dự Đoán Category")
        btn_frame = ttk.Frame(tab)
        btn_frame.pack(pady=20)
        ttk.Button(btn_frame, text="Chạy GaussianNB", command=self.run_ml).pack(side='left', padx=10)
        ttk.Button(btn_frame, text="Hiển thị Biểu đồ Gaussian", command=self.show_gaussian_plot).pack(side='left', padx=10)
    
    def run_ml(self):
        data = df[['price', 'rating_average', 'review_count', 'category']].copy()
        data = data.dropna(subset=['price', 'category'])
        le = LabelEncoder()
        data['category_encoded'] = le.fit_transform(data['category'])
        X = data[['price', 'rating_average', 'review_count']]
        y = data['category_encoded']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        model = GaussianNB()
        model.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, model.predict(X_test))
        messagebox.showinfo("Kết quả GaussianNB", 
                          f"Độ chính xác mô hình: {accuracy:.2%}\n\n"
                          f"Số lớp category: {len(le.classes_)}")
    
    def show_gaussian_plot(self):
        data = df[['price', 'rating_average', 'review_count', 'category']].dropna()
        top_cats = data['category'].value_counts().head(5).index.tolist()
        data = data[data['category'].isin(top_cats)]
        features = ['price', 'rating_average', 'review_count']
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Phân Phối Gaussian theo Category (Top 5)', fontsize=16, fontweight='bold')
        colors = plt.cm.tab10(np.linspace(0, 1, len(top_cats)))
        for i, feature in enumerate(features):
            ax = axes[i]
            for j, cat in enumerate(top_cats):
                subset = data[data['category'] == cat][feature]
                if len(subset) < 5: continue
                mu, std = norm.fit(subset)
                xmin, xmax = subset.min(), subset.max()
                x = np.linspace(xmin, xmax, 100)
                ax.hist(subset, bins=20, density=True, alpha=0.6, color=colors[j], label=cat)
                ax.plot(x, norm.pdf(x, mu, std), color=colors[j], lw=2, label=f'{cat} (μ={mu:.1f})')
            ax.set_title(f'Phân phối {feature}')
            ax.set_xlabel(feature)
            ax.set_ylabel('Mật độ xác suất')
            ax.legend()
            ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def create_stats_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="📈 Thống Kê")
        stats = f"""Tổng sản phẩm : {len(df):,}
Số Brand       : {df['brand'].nunique()}
Số Category    : {df['category'].nunique()}
Giá trung bình : {df['price'].mean():,.0f} ₫"""
        ttk.Label(tab, text=stats, font=("Arial", 12)).pack(pady=40)

if __name__ == "__main__":
    root = tk.Tk()
    app = ProductApp(root)
    root.mainloop()