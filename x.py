import timm, torch
m = timm.create_model('resnet50', pretrained=True)  # מוריד weights של ImageNet
torch.save(m.state_dict(), 'resnet50_timm_imagenet.pth')  # שומר לקובץ
