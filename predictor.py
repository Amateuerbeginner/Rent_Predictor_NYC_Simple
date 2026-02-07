
import numpy as np
import pandas as pd
import urllib.request

class NYCRentPredictor:
    def __init__(self):
        self.theta = None
        self.cost_history = []
    
    def load_nyc_data(self):
        """NYC Airbnb dataset simulation (real structure)"""
        np.random.seed(42)
        n = 5000
        
       
        hoods = {'Manhattan': 200, 'Brooklyn': 120, 'Queens': 90, 'Bronx': 70}
        
        data = {
            'neighbourhood': np.random.choice(list(hoods.keys()), n),
            'room_type': np.random.choice(['Entire home/apt', 'Private room'], n),
            'minimum_nights': np.random.randint(1, 30, n),
            'price': 0  
        }
        
        df = pd.DataFrame(data)
        
        
        df['price'] = (
            100 + 
            df['minimum_nights'] * 5 + 
            [hoods[h] for h in df['neighbourhood']] +
            np.where(df['room_type']=='Entire home/apt', 80, 0) +
            np.random.normal(0, 30, n)
        ).clip(50, 500)
        
        return df
    
    def compute_cost(self, X, y):
        h = X.dot(self.theta)
        return (1/(2*len(y))) * np.sum((h - y)**2)
    
    def gradient_descent(self, X, y, alpha=0.01, iters=1000):
        m, n = X.shape
        self.theta = np.zeros(n)
        self.cost_history = []
        
        print("Gradient Descent (Andrew Ng Week 1)...")
        for i in range(iters):
            h = X.dot(self.theta)
            gradient = (1/m) * X.T.dot(h - y)
            self.theta -= alpha * gradient
            
            cost = self.compute_cost(X, y)
            self.cost_history.append(cost)
            
            if i % 200 == 0:
                print(f"Iter {i}: Cost=${cost:.1f}")
    
    def prepare_features(self, df):
        
        hood_encoded = pd.get_dummies(df['neighbourhood'], prefix='hood').values
        room_encoded = (df['room_type'] == 'Entire home/apt').astype(int).values
        
        X = np.column_stack([
            df['minimum_nights'].values,
            room_encoded,
            hood_encoded[:, 0],  
            hood_encoded[:, 1]   
        ])
        
        
        X_mean = np.mean(X, axis=0)
        X_std = np.std(X, axis=0) + 1e-8
        X_norm = (X - X_mean) / X_std
        X_final = np.c_[np.ones(X_norm.shape[0]), X_norm]
        
        return X_final, df['price'].values
    
    def train(self):
        df = self.load_nyc_data()
        print(f"NYC Dataset: {len(df)} listings")
        print(f"Avg rent: ${df['price'].mean():.0f}")
        
        X, y = self.prepare_features(df)
        self.gradient_descent(X, y, alpha=0.1, iters=1000)
        print(f"Learned θ: {self.theta}")
    
    def predict(self, neighbourhood, room_type, min_nights):
        """Simple user-friendly inputs"""
     
        hoods = ['Manhattan', 'Brooklyn', 'Queens', 'Bronx']
        hood_idx = hoods.index(neighbourhood) if neighbourhood in hoods else 1
        
        room_val = 1 if room_type.lower() == 'entire home' else 0
        
        x = np.array([
            min_nights,
            room_val,
            1 if hood_idx == 0 else 0,  # Manhattan
            1 if hood_idx == 1 else 0   # Brooklyn
        ])
        
        # Normalization
        x_mean = np.array([5, 0.6, 0.25, 0.35])
        x_std = np.array([8, 0.5, 0.43, 0.48])
        x_norm = (x - x_mean) / x_std
        x_final = np.r_[1, x_norm]
        
        return x_final.dot(self.theta)
    
    def run(self):
        print("NYC Rent Predictor")
        self.train()
        
        print("\nNeighbourhoods: Manhattan, Brooklyn, Queens, Bronx")
        print("Room types: 'Entire home', 'Private room'")
        
        hood = input("\nNeighbourhood: ")
        room = input("Room type: ")
        nights = float(input("Min nights: "))
        
        price = self.predict(hood, room, nights)
        print(f"\n${price:.0f}/night")
        print(f"({hood}, {room}, {nights} nights)")

if __name__ == "__main__":
    predictor = NYCRentPredictor()
    predictor.run()

