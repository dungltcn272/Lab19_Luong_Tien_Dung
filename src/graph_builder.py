import networkx as nx
import matplotlib.pyplot as plt

class GraphBuilder:
    def __init__(self):
        self.graph = nx.DiGraph()

    def add_triples(self, triples: list[tuple[str, str, str]]):
        """
        Thêm các bộ ba vào đồ thị NetworkX.
        Khử trùng lặp (Deduplication): NetworkX tự động quản lý. 
        Nếu thêm một node đã tồn tại (dựa trên tên node), nó sẽ không tạo ra node mới.
        """
        for subject, predicate, object_ in triples:
            # Thêm nodes
            self.graph.add_node(subject)
            self.graph.add_node(object_)
            
            # Thêm edge đại diện cho quan hệ
            self.graph.add_edge(subject, object_, relation=predicate)
    
    def get_graph(self):
        return self.graph
    
    def visualize(self, output_path: str = "knowledge_graph.png"):
        """
        Vẽ đồ thị ra màn hình bằng Matplotlib và lưu thành file ảnh (Deliverable #2).
        """
        plt.figure(figsize=(12, 8))
        
        # Chọn layout cho đồ thị (spring_layout giúp các node cách đều nhau)
        pos = nx.spring_layout(self.graph, k=0.5, seed=42)
        
        # Vẽ các nodes
        nx.draw_networkx_nodes(self.graph, pos, node_size=2500, node_color='#87CEFA', edgecolors='gray')
        
        # Vẽ edges
        nx.draw_networkx_edges(self.graph, pos, width=1.5, arrowsize=20, edge_color='gray')
        
        # Thêm nhãn cho nodes
        nx.draw_networkx_labels(self.graph, pos, font_size=9, font_family="sans-serif", font_weight="bold")
        
        # Thêm nhãn cho edges (các mối quan hệ)
        edge_labels = nx.get_edge_attributes(self.graph, 'relation')
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels, font_size=8, font_color='red')
        
        plt.title("Tech Company Knowledge Graph", fontsize=15, fontweight='bold')
        plt.axis('off')  # Ẩn trục tọa độ
        plt.tight_layout()
        
        # Lưu ra file ảnh
        plt.savefig(output_path, dpi=300)
        print(f"-> Đã xuất hình ảnh đồ thị ra file: {output_path}")
        
        # Giải phóng bộ nhớ matplotlib
        plt.close()
