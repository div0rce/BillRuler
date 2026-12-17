"""One-time: XFeat network -> xfeat.onnx (gray input, any size that divides by 32). Needs torch; the app does not."""
import sys; sys.path.insert(0,'dl/xfeat')
import torch
from modules.model import XFeatModel
net=XFeatModel().eval(); net.load_state_dict(torch.load('dl/xfeat/weights/xfeat.pt',map_location='cpu'))
net._unfold2d=lambda x,ws:torch.nn.functional.pixel_unshuffle(x,ws)   # same result, and allows any image size
class Wrap(torch.nn.Module):
    def __init__(s): super().__init__(); s.net=net
    def forward(s,gray):
        desc,keys,trust=s.net(gray)
        heat=torch.nn.functional.pixel_shuffle(keys.softmax(1)[:,:64],8)   # 8x8 cells -> full size keypoint map
        return torch.nn.functional.normalize(desc,dim=1),heat,trust
torch.onnx.export(Wrap().eval(),torch.rand(1,1,448,800),'xfeat.onnx',input_names=['gray'],output_names=['desc','heat','trust'],dynamic_axes={'gray':{2:'h',3:'w'},'desc':{2:'h8',3:'w8'},'heat':{2:'h',3:'w'},'trust':{2:'h8',3:'w8'}},opset_version=17,dynamo=False)
