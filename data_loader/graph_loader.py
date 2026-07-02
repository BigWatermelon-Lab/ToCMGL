import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.neighbors import NearestNeighbors
from transformers import BertTokenizer
from torch_geometric.data import Data, Batch

class GraphMsmmDataset(Dataset):
    def __init__(self, cfg: dict, data_list: list, tokenizer: BertTokenizer, split='train'):
        super(GraphMsmmDataset, self).__init__()
        self.cfg = cfg
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.split = split

        self.data_root = cfg.get('data_root', '')

        graph_cfg = cfg.get('graph_input', {})
        self.features_root = graph_cfg.get('features_root', '')
        self.k_knn = graph_cfg.get('k_knn', 5)
        
        if not os.path.isdir(self.features_root):
             print(f"[Warning] Graph features root not found: {self.features_root}")

    def __len__(self):
        return len(self.data_list)
        
    def _build_graph_data(self, node_features: torch.Tensor):

        features_np = node_features.cpu().numpy()
        num_nodes = len(features_np)
        
        k_neighbors = min(self.k_knn, num_nodes - 1)
        if k_neighbors <= 0:
            edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        else:
            knn = NearestNeighbors(n_neighbors=k_neighbors + 1, algorithm='auto', n_jobs=1).fit(features_np)
            _, indices = knn.kneighbors(features_np)
            source_nodes = np.repeat(np.arange(num_nodes), k_neighbors)
            target_nodes = indices[:, 1:].flatten()
            edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)

        if self.split == 'train':
            noise = torch.randn_like(node_features) * 0.1 
            node_features_aug = node_features + noise
        else:
            node_features_aug = node_features.clone()

        data_orig = Data(x=node_features, edge_index=edge_index)
        data_aug = Data(x=node_features_aug, edge_index=edge_index)

        return data_orig, data_aug

    def __getitem__(self, index):
        item = self.data_list[index]
        result_dict = {
            'label': torch.tensor(int(item["label"])),
            'id': '-'.join(item['image'])
        }

        text_list = item["text"]
        text = " ".join(text_list) if isinstance(text_list, list) else text_list
        text_aug = '[CLS] ' + text + ' [SEP] '
        fixed_encode_kwargs = {'padding': 'max_length', 'max_length': 200, 'truncation': True, 'return_tensors': "pt"}
        
        text_token = self.tokenizer(text, **fixed_encode_kwargs)
        text_aug_token = self.tokenizer(text_aug, **fixed_encode_kwargs)
        
        result_dict.update({
            'input_ids': text_token.input_ids.squeeze(),
            'token_type_ids': text_token.token_type_ids.squeeze(),
            'attention_mask': text_token.attention_mask.squeeze(),
            'input_ids_aug': text_aug_token.input_ids.squeeze(),
            'token_type_ids_aug': text_aug_token.token_type_ids.squeeze(),
            'attention_mask_aug': text_aug_token.attention_mask.squeeze(),
        })

        image_filename = item['image'][0]
        base_filename = os.path.splitext(image_filename)[0]
        feature_path = os.path.join(self.features_root, f"{base_filename}_nodes.pt")

        try:
            node_features = torch.load(feature_path, map_location='cpu')
            graph_data, graph_data_aug = self._build_graph_data(node_features)
            result_dict['graph_data'] = graph_data
            result_dict['graph_data_aug'] = graph_data_aug
        except FileNotFoundError:
            dummy_feat = torch.zeros((16, 2048), dtype=torch.float)
            graph_data, graph_data_aug = self._build_graph_data(dummy_feat)
            result_dict['graph_data'] = graph_data
            result_dict['graph_data_aug'] = graph_data_aug

        return result_dict

class GraphCollateFn:
    def __call__(self, batch):
        elem = batch[0]
        collated = {}
        # 1. Graph Batching
        collated['graph_data'] = Batch.from_data_list([d['graph_data'] for d in batch])
        collated['graph_data_aug'] = Batch.from_data_list([d['graph_data_aug'] for d in batch])
        # 2. Tensor Stacking
        ignore_keys = ['graph_data', 'graph_data_aug', 'id']
        keys_to_stack = [k for k in elem.keys() if k not in ignore_keys]
        for key in keys_to_stack:
            collated[key] = torch.stack([d[key] for d in batch])
        collated['id'] = [d['id'] for d in batch]
        return collated

def build_graph_data_loader(split, _type, all_cfg, tokenizer, seed=0):
    try:
        cfg = all_cfg['dataset'][split][_type]
    except KeyError:
        raise KeyError(f"Config for dataset '{_type}' not found.")

    if 'graph_input' in all_cfg:
        cfg['graph_input'] = all_cfg['graph_input'].copy()

    graph_cfg = cfg.get('graph_input', {})
    if 'dataset_roots' in graph_cfg:
        specific_root = graph_cfg['dataset_roots'].get(_type)
        if specific_root:
            cfg['graph_input']['features_root'] = specific_root

    print(f"INFO: Loading Dataset [{_type}] in GRAPH mode. Root: {cfg['graph_input'].get('features_root')}")

    cfg['bert_model'] = all_cfg['dataset']['bert_model']
    cfg['text_encode'] = all_cfg['dataset'][split].get('text_encode', {})
    
    with open(cfg["data_list"], mode='r', encoding='utf-8') as f:
        data_list = json.load(f)

    dataset = GraphMsmmDataset(cfg, data_list, tokenizer, split=split)
    
    loader = DataLoader(
        dataset,
        batch_size=all_cfg['dataset']['batch_size'],
        shuffle=(split == 'train'),
        num_workers=all_cfg['dataset'].get("workers", 4),
        pin_memory=True,
        drop_last=(split == 'train'),
        collate_fn=GraphCollateFn()
    )
    return loader