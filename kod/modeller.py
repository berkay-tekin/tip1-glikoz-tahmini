import numpy as np, torch, torch.nn as nn, time
torch.set_num_threads(2)

class LSTMTahmin(nn.Module):
    def __init__(self, girdi, gizli=64, birakma=0.2):
        super().__init__()
        self.lstm = nn.LSTM(girdi, gizli, batch_first=True)
        self.bas  = nn.Sequential(nn.Dropout(birakma), nn.Linear(gizli,32),
                                  nn.ReLU(), nn.Linear(32,1))
    def forward(self,x):
        o,_ = self.lstm(x)
        return self.bas(o[:,-1]).squeeze(-1)

class CNNTahmin(nn.Module):
    def __init__(self, girdi, kanal=80, birakma=0.2):
        super().__init__()
        self.g = nn.Sequential(
            nn.Conv1d(girdi,kanal,3,padding=1), nn.ReLU(),
            nn.Conv1d(kanal,kanal,3,padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.bas = nn.Sequential(nn.Dropout(birakma), nn.Linear(kanal,32),
                                 nn.ReLU(), nn.Linear(32,1))
    def forward(self,x):
        return self.bas(self.g(x.transpose(1,2)).squeeze(-1)).squeeze(-1)

def parametre(m): return sum(p.numel() for p in m.parameters())

def egit(model, Xe, ye, Xd, yd, epoch=40, yigin=256, lr=1e-3, sabir=6, agirlik=None, sessiz=True):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xe_t, ye_t = torch.from_numpy(Xe), torch.from_numpy(ye)
    Xd_t, yd_t = torch.from_numpy(Xd), torch.from_numpy(yd)
    we = torch.from_numpy(agirlik) if agirlik is not None else None
    n = len(Xe_t); eniyi = (1e18, None); kotu = 0
    for ep in range(epoch):
        model.train()
        p = torch.randperm(n)
        for i in range(0, n, yigin):
            b = p[i:i+yigin]
            opt.zero_grad()
            cik = model(Xe_t[b])
            kayip = (cik-ye_t[b])**2
            if we is not None: kayip = kayip*we[b]
            kayip.mean().backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            dk = float(((model(Xd_t)-yd_t)**2).mean())
        if dk < eniyi[0]-1e-5:
            eniyi = (dk, {k:v.clone() for k,v in model.state_dict().items()}); kotu=0
        else:
            kotu += 1
            if kotu >= sabir: break
        if not sessiz: print(f"  ep{ep:02d} dogrulama MSE {dk:.2f}")
    model.load_state_dict(eniyi[1])
    return model, ep+1

def tahmin(model, X, yigin=2048):
    model.eval(); cik=[]
    with torch.no_grad():
        for i in range(0,len(X),yigin):
            cik.append(model(torch.from_numpy(X[i:i+yigin])).numpy())
    return np.concatenate(cik)
