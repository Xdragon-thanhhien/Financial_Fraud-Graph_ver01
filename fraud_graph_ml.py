import os
import time
import json
import random
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

def generate_synthetic_fraud_dataset(num_users=600):
    random.seed(42)
    np.random.seed(42)
    
    user_ids = [f"USER-{i:04d}" for i in range(1, num_users + 1)]
    
    # 1. Định nghĩa các tập nhóm lừa đảo (Fraud Rings)
    ring_a_members = user_ids[10:25] # 15 users - nhóm chia sẻ thiết bị/SĐT
    ring_b_members = user_ids[50:65] # 15 users - nhóm rửa tiền vòng tròn
    ring_c_mules = user_ids[100:120] # 20 users - nhóm chân rết gom tiền
    master_mule = user_ids[120]      # Đầu nậu nhận tiền chính
    
    fraud_users = set(ring_a_members + ring_b_members + ring_c_mules + [master_mule])
    
    shared_devices = [f"DEV-{i:03d}" for i in range(1, 50)]
    shared_phones = [f"PHONE-{i:03d}" for i in range(1, 50)]
    
    # 2. Cạnh liên kết thuộc tính (Attribute Sharing - Vô hướng)
    attribute_edges = []
    for user in user_ids:
        if user not in fraud_users:
            if random.random() < 0.1:
                attribute_edges.append((user, random.choice(shared_devices)))
            if random.random() < 0.1:
                attribute_edges.append((user, random.choice(shared_phones)))
        else:
            if user in ring_a_members:
                for dev in shared_devices[0:3]:
                    attribute_edges.append((user, dev))
                for ph in shared_phones[0:2]:
                    attribute_edges.append((user, ph))
            elif random.random() < 0.4:
                attribute_edges.append((user, random.choice(shared_devices)))
                attribute_edges.append((user, random.choice(shared_phones)))

    # 3. Giao dịch tài chính (Transactions - Có hướng)
    transaction_edges = []
    tx_amounts = {user: [] for user in user_ids}
    
    # Giao dịch thường ngày ngẫu nhiên
    for _ in range(1500):
        sender = random.choice(user_ids)
        receiver = random.choice(user_ids)
        if sender != receiver:
            amount = round(random.uniform(10, 500), 2)
            transaction_edges.append((sender, receiver, amount))
            tx_amounts[sender].append(amount)
            
    # Tạo hành vi rửa tiền vòng tròn cho Ring B (Circular Loops)
    for i in range(len(ring_b_members)):
        sender = ring_b_members[i]
        receiver = ring_b_members[(i + 1) % len(ring_b_members)]
        amount = round(random.uniform(5000, 15000), 2)
        transaction_edges.append((sender, receiver, amount))
        tx_amounts[sender].append(amount)
        
    # Tạo hành vi gom tiền của Ring C
    for mule in ring_c_mules:
        amount = round(random.uniform(1000, 3000), 2)
        transaction_edges.append((mule, master_mule, amount))
        tx_amounts[mule].append(amount)

    return user_ids, fraud_users, attribute_edges, transaction_edges, tx_amounts

def main():
    print("================================================================================")
    print("GML PIPELINE: TRÍCH XUẤT ĐẶC TRƯNG ĐỒ THỊ & HUẤN LUYỆN HỌC MÁY PHÁT HIỆN GIAN LẬN")
    print("================================================================================")
    
    user_ids, fraud_users, attribute_edges, transaction_edges, tx_amounts = generate_synthetic_fraud_dataset()
    print(f"-> Đã sinh thành công dữ liệu giả lập mạng lưới:")
    print(f"   * Tổng số khách hàng: {len(user_ids)}")
    print(f"   * Số lượng tài khoản gian lận (Ground Truth labels): {len(fraud_users)}")
    print(f"   * Số cạnh liên kết thuộc tính: {len(attribute_edges)}")
    print(f"   * Số lượng giao dịch tài chính: {len(transaction_edges)}")

    # Xây dựng cấu trúc đồ thị
    G_attr = nx.Graph()
    G_attr.add_edges_from(attribute_edges)
    
    G_tx = nx.DiGraph()
    for u, v, w in transaction_edges:
        if G_tx.has_edge(u, v):
            G_tx[u][v]['weight'] += w
        else:
            G_tx.add_edge(u, v, weight=w)

    print("\n-> Đang tính toán các chỉ số đồ thị nâng cao (GML Features)...")
    start_feat = time.perf_counter()
    
    # 1. Connected Components size (Sức kết hợp thuộc tính)
    components = list(nx.connected_components(G_attr))
    node_to_comp_size = {}
    for comp in components:
        comp_size = len(comp)
        for node in comp:
            node_to_comp_size[node] = comp_size
            
    # 2. PageRank
    pagerank_scores = nx.pagerank(G_tx, weight='weight')
    
    # 3. Centralities
    in_degree_cent = nx.in_degree_centrality(G_tx)
    out_degree_cent = nx.out_degree_centrality(G_tx)
    clustering_coeff = nx.clustering(G_tx.to_undirected())
    
    # 4. Tìm thành phần liên thông mạnh (Strongly Connected Components) để nhận diện vòng rửa tiền O(V+E)
    # Bất kỳ nút nào thuộc SCC có kích thước > 1 đều nằm trong ít nhất một chu trình vòng tròn (cycle)
    scc_list = list(nx.strongly_connected_components(G_tx))
    nodes_in_cycles = set()
    for scc in scc_list:
        if len(scc) > 1:
            nodes_in_cycles.update(scc)

    # Gộp đặc trưng
    features_list = []
    for user in user_ids:
        amounts = tx_amounts.get(user, [])
        total_spend = sum(amounts)
        avg_spend = np.mean(amounts) if amounts else 0.0
        max_spend = max(amounts) if amounts else 0.0
        tx_count = len(amounts)
        
        shared_entity_group_size = node_to_comp_size.get(user, 1)
        pr_score = pagerank_scores.get(user, 0.0)
        in_deg = in_degree_cent.get(user, 0.0)
        out_deg = out_degree_cent.get(user, 0.0)
        local_cluster = clustering_coeff.get(user, 0.0)
        in_cycle_flag = 1.0 if user in nodes_in_cycles else 0.0
        
        is_fraud = 1.0 if user in fraud_users else 0.0
        
        features_list.append({
            "user_id": user,
            "total_spend": total_spend,
            "avg_spend": avg_spend,
            "max_spend": max_spend,
            "tx_count": tx_count,
            "shared_entity_group_size": shared_entity_group_size,
            "pagerank_score": pr_score,
            "in_degree_centrality": in_deg,
            "out_degree_centrality": out_deg,
            "clustering_coefficient": local_cluster,
            "in_cycle_flag": in_cycle_flag,
            "is_fraud": is_fraud
        })
        
    df_dataset = pd.DataFrame(features_list)
    end_feat = time.perf_counter()
    print(f"-> Trích xuất thành công {df_dataset.shape[1] - 2} đặc trưng trong {(end_feat - start_feat)*1000:.2f} ms!")

    X = df_dataset.drop(columns=["user_id", "is_fraud"])
    y = df_dataset["is_fraud"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    print("\n-> Đang huấn luyện bộ phân loại học máy Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    print("-> Huấn luyện mô hình học máy thành công!")

    # Đánh giá
    print("\n================================================================================")
    print("BÁO CÁO ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH HỌC MÁY TRÊN ĐỒ THỊ (GML MODEL EVALUATION)")
    print("================================================================================")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    print("1. Ma trận nhầm lẫn (Confusion Matrix):")
    cm = confusion_matrix(y_test, y_pred)
    print(f"   - Đúng người dùng sạch: {cm[0][0]}")
    print(f"   - Bỏ sót gian lận:     {cm[1][0]}")
    print(f"   - Phát hiện đúng gian lận: {cm[1][1]}")
    print(f"   - Phát hiện oan:       {cm[0][1]}")
    print("--------------------------------------------------------------------------------")
    
    print("2. Chỉ số hiệu năng chi tiết (Classification Report):")
    print(classification_report(y_test, y_pred, target_names=["NORMAL", "FRAUD"]))
    print("--------------------------------------------------------------------------------")
    
    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"3. Chỉ số ROC-AUC Score: {roc_auc:.4f}")
    print("================================================================================")

    # Biểu đồ
    importances = model.feature_importances_
    feature_names = X.columns
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    colors = ['#ff4d4d' if name in ["shared_entity_group_size", "pagerank_score", "in_degree_centrality", "out_degree_centrality", "clustering_coefficient", "in_cycle_flag"] else '#3399ff' for name in feature_names[indices]]
    
    plt.barh(range(X.shape[1]), importances[indices], color=colors, align='center')
    plt.yticks(range(X.shape[1]), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance Score')
    plt.title('GML Features vs Traditional Features Importance Analysis')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    plot_path = "/workspace/scratch/gml_feature_importance.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"-> Đồ thị phân tích đặc trưng đã được lưu tại: {plot_path}")

    # Lưu audit log
    audit_results = {
        "model_type": "RandomForestClassifier",
        "total_samples": len(user_ids),
        "roc_auc_score": float(roc_auc),
        "confusion_matrix": {
            "tn": int(cm[0][0]),
            "fp": int(cm[0][1]),
            "fn": int(cm[1][0]),
            "tp": int(cm[1][1])
        },
        "feature_importances": {feature_names[i]: float(importances[i]) for i in indices}
    }
    
    audit_path = "/workspace/scratch/gml_model_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2)
    print(f"-> Đã lưu trữ tệp nhật ký kiểm toán mô hình học máy tại: {audit_path}")

if __name__ == "__main__":
    main()
