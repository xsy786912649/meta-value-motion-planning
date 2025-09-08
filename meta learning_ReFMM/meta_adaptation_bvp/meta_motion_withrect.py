import torchvision
import torch
from torch import nn 
from torch.utils.data import Dataset,DataLoader,TensorDataset
from torchvision import datasets, transforms
import time
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
from torch.nn import functional as F
import math

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

bias_obstacles=0
goal_radius=0.5
obs1_r=0.8
obs2_r=0.8

obstacle_yes=0
obstacle_rect_yes=0
#model_str=['r=2//model_unicycle_noob_metatest_1_4_old.pkl','r=2//model_unicycle_noob_metatest_1_1_old.pkl','r=2//model_unicycle_noob_metatest_4_1_old.pkl','r=2//model_unicycle_noob_metatest_4_4_old.pkl']
#model_str=['r=2//8//model_unicycle_noob_metatest_1_4.pkl','r=2//8//model_unicycle_noob_metatest_1_1.pkl','r=2//8//model_unicycle_noob_metatest_4_1.pkl','r=2//8//model_unicycle_noob_metatest_4_4.pkl']
#model_str=['r=2//10//model_unicycle_noob_metatest_1_4.pkl','r=2//10//model_unicycle_noob_metatest_1_1.pkl','r=2//10//model_unicycle_noob_metatest_4_1.pkl','r=2//10//model_unicycle_noob_metatest_4_4.pkl']
#model_str=['r=2//6//model_unicycle_noob_metatest_1_4.pkl','r=2//6//model_unicycle_noob_metatest_1_1.pkl','r=2//6//model_unicycle_noob_metatest_4_1.pkl','r=2//6//model_unicycle_noob_metatest_4_4.pkl']
#model_str=['r=2//4//model_unicycle_noob_metatest_1_4.pkl','r=2//4//model_unicycle_noob_metatest_1_1.pkl','r=2//4//model_unicycle_noob_metatest_4_1.pkl','r=2//4//model_unicycle_noob_metatest_4_4.pkl']
#model_str=['r=2//2//model_unicycle_noob_metatest_1_4.pkl','r=2//2//model_unicycle_noob_metatest_1_1.pkl','r=2//2//model_unicycle_noob_metatest_4_1.pkl','r=2//2//model_unicycle_noob_metatest_4_4.pkl']
#model_str=['r=2//12//model_unicycle_noob_metatest_1_4.pkl','r=2//12//model_unicycle_noob_metatest_1_1.pkl','r=2//12//model_unicycle_noob_metatest_4_1.pkl','r=2//12//model_unicycle_noob_metatest_4_4.pkl']
#model_str=['r=2//16//model_unicycle_noob_metatest_1_4.pkl','r=2//16//model_unicycle_noob_metatest_1_1.pkl','r=2//16//model_unicycle_noob_metatest_4_1.pkl','r=2//16//model_unicycle_noob_metatest_4_4.pkl']
#model_str=['r=2//32//model_unicycle_noob_metatest_1_4.pkl','r=2//32//model_unicycle_noob_metatest_1_1.pkl','r=2//32//model_unicycle_noob_metatest_4_1.pkl','r=2//32//model_unicycle_noob_metatest_4_4.pkl']

model_str=['./pkl_withrect/1.0_4.0.pkl','./pkl_withrect/1.0_1.0.pkl','./pkl_withrect/4.0_1.0.pkl','./pkl_withrect/4.0_4.0.pkl']

bias_goal=[[-1.5,1.5],[-1.5,-1.5],[1.5,-1.5],[1.5,1.5]]

'''
model_str=['./pkl_withrect/1.0_4.0.pkl']
bias_goal=[[-1.5,1.5]]
'''
model_str=['./pkl_withrect/4.0_4.0.pkl']
bias_goal=[[1.5,1.5]]

model_str=['./pkl_bvp/4.0_4.0.pkl']
bias_goal=[[1.5,1.5]]

'''
model_str=['./pkl_withrect/4.0_1.0.pkl']
bias_goal=[[1.5,-1.5]]

model_str=['./pkl_withrect/1.0_1.0.pkl']
bias_goal=[[-1.5,-1.5]]
'''

#initial_point=[[2.5,2.5,-0.125*np.pi]]
#initial_point=[[2.5,-4.5,-0.0*np.pi]]
#initial_point=[[-4,-4,-0.25*np.pi]]
#initial_point=[[-3,-3,+0.25*np.pi]]

initial_point=[[-4.0,2.0,-0.1*np.pi],[2.5,2.5,-0.125*np.pi],[2.5,-4.5,-0.5*np.pi],[-4,-4,-0.25*np.pi],[-3,-3,+0.25*np.pi],[-2.5,-4.0,0.25*np.pi]]


class Model(torch.nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.params = [
                    torch.Tensor(512, 6).uniform_(-1./math.sqrt(6), 1./math.sqrt(6)).requires_grad_(),
                    torch.Tensor(512).zero_().requires_grad_(),

                    torch.Tensor(256, 512).uniform_(-1./math.sqrt(512), 1./math.sqrt(512)).requires_grad_(),
                    torch.Tensor(256).zero_().requires_grad_(),

                    torch.Tensor(256, 256).uniform_(-1./math.sqrt(256), 1./math.sqrt(256)).requires_grad_(),
                    torch.Tensor(256).zero_().requires_grad_(),

                    torch.Tensor(128, 256).uniform_(-1./math.sqrt(256), 1./math.sqrt(256)).requires_grad_(),
                    torch.Tensor(128).zero_().requires_grad_(),

                    torch.Tensor(1, 128).uniform_(-1./math.sqrt(128), 1./math.sqrt(128)).requires_grad_(),
                    torch.Tensor(1).zero_().requires_grad_(),
                ]

    def dense(self, x, params):
        x = F.linear(x, params[0], params[1])
        x = F.relu(x)

        x = F.linear(x, params[2], params[3])
        x = F.relu(x)

        x = F.linear(x, params[4], params[5])
        x = F.relu(x)

        x = F.linear(x, params[6], params[7])
        x = F.relu(x)

        x = F.linear(x, params[8], params[9])
        return x

    def input_process(self, x):
        x_position,x_theta=x.split([2,1],dim=1)
        x_sin=torch.sin(x_theta)/4.0
        x_cos=torch.cos(x_theta)/4.0
        x_sin_2=torch.sin(2*x_theta)/4.0
        x_cos_2=torch.cos(2*x_theta)/4.0
        return torch.cat((x_position,x_sin,x_cos,x_sin_2,x_cos_2), 1)

    def forward(self, x, params):
        return self.dense(self.input_process(x), params)


def predict(model, pre_x):
    outputs=[]
    pre=torch.tensor(pre_x).to(device)
    with torch.no_grad():
        inputs = pre.to(device)
        output = model.dense(model.input_process(inputs).float().to(device),model.params) #for V
        outputs = output.cpu().numpy()
    outputs=np.array(outputs)
    return outputs

def generate_seq(model,position_now,bias_goal):
    position_list=[]
    i=0
    cost=0
    j=0
    while i<2000:
        i=i+1
        if (position_now[0]-bias_goal[0]-2.5)*(position_now[0]-bias_goal[0]-2.5)+(position_now[1]-bias_goal[1]-2.5)*(position_now[1]-bias_goal[1]-2.5)<goal_radius*goal_radius:
            position_list.append(position_now)
            if j==0:
                print("cost")
                print(cost)
                j=i
                #print('goal')
                #break 
        #elif position_now[0]<-5 or position_now[0]>5 or position_now[1]<-5 or position_now[1]>5:
        #    print('out')
            
        else:
            a=np.random.uniform(0.3,0.4)
            b=np.random.uniform(0.1,0.4)
            pre_x=[]
            pre_x.append([position_now[0]-b,position_now[1],position_now[2]])
            pre_x.append([position_now[0],position_now[1]-b,position_now[2]])
            pre_x.append([position_now[0]+b,position_now[1],position_now[2]])
            pre_x.append([position_now[0],position_now[1]+b,position_now[2]])
            pre_x.append([position_now[0],position_now[1],position_now[2]-a])
            pre_x.append([position_now[0],position_now[1],position_now[2]+a])
            pre_x.append([position_now[0],position_now[1],position_now[2]])
            pre_v=np.array(predict(model, pre_x)).tolist()
            u1=(pre_v[5][0]-pre_v[6][0])/a/(-2)
            u2=(pre_v[6][0]-pre_v[4][0])/a/(-2)
            u0=u1
            if np.abs(u2)>np.abs(u1):
                u0=u2
            u=[(pre_v[2][0]-pre_v[0][0])/(b*2)/(-2)*np.cos(position_now[2])+(pre_v[3][0]-pre_v[1][0])/(b*2)/(-2)*np.sin(position_now[2]),(pre_v[5][0]-pre_v[4][0])/(2*a)/(-2)]
            if np.abs(u[0])<0.1:
                if u[0]>0:
                    u[0]=0.3
                elif u[0]<0:
                    u[0]=-0.3
            position_now=[position_now[0]+u[0]*0.01*np.cos(position_now[2]),position_now[1]+u[0]*0.01*np.sin(position_now[2]),position_now[2]+u[1]*0.01]
            if np.abs(u[0])<0.05:
               print("control:    "+str(u))
               print("position:    "+str(position_now))
            position_list.append(position_now)
            cost+=0.01*(1+u[0]*u[0]+u[1]*u[1])
    return np.array(position_list)

def update(number):
    for i in range(len(bias_goal)*len(initial_point)):
        xx=xx_list[i]
        yy=yy_list[i]
        point_ani_list[i].set_data(xx[number], yy[number])
        #text_pt.set_position(xx[number], yy[number]) #更新文本位置
        #text_pt.set_text("x=%.3f, y=%.3f" %(xx[number], yy[number]))
    return point_ani_list

position_array_list=[]
xx_list=[]
yy_list=[]
for i in range(len(bias_goal)):
    for j in range(len(initial_point)):
        model = torch.load(model_str[i])
        model =model.to(device)
        model.eval()

        position_array=generate_seq(model,initial_point[j],bias_goal[i])
        xx = position_array[:,0]
        yy = position_array[:,1]
        position_array_list.append(position_array)
        xx_list.append(xx)
        yy_list.append(yy)

fig = plt.figure(tight_layout=True)


if obstacle_yes:
    theta = np.arange(0, 2*np.pi, 0.01)
    x = 0.9 * np.cos(theta)-1
    y = 0.9 * np.sin(theta)-1
    plt.plot(x,y,'k--', linewidth=3)

    if obstacle_rect_yes:
        x1 = np.arange(0, obs1_r, 0.01)
        y1 = np.arange(0, obs1_r, 0.01)
        x= x1+2-obs1_r
        y= y1-2
        plt.plot(x,y,'k--', linewidth=3)
        x=x1+2
        y= y1-2-obs1_r
        plt.plot(x,y,'k--', linewidth=3)
        x=-x1+2+obs1_r
        y= y1-2
        plt.plot(x,y,'k--', linewidth=3)
        x=x1+2-obs1_r
        y= -y1-2
        plt.plot(x,y,'k--', linewidth=3)

        x= x1-2-obs1_r
        y= y1+2
        plt.plot(x,y,'k--', linewidth=3)
        x=x1-2
        y= y1+2-obs1_r
        plt.plot(x,y,'k--', linewidth=3)
        x=-x1-2+obs1_r
        y= y1+2
        plt.plot(x,y,'k--', linewidth=3)
        x=x1-2-obs1_r
        y= -y1+2
        plt.plot(x,y,'k--', linewidth=3)


for i in range(len(bias_goal)):
    theta = np.arange(0, 2*np.pi, 0.01)
    x = goal_radius * np.cos(theta)+2.5+bias_goal[i][0]
    y = goal_radius * np.sin(theta)+2.5+bias_goal[i][1]
    plt.plot(x,y,'black')

point_ani_list=[]
for i in range(len(bias_goal)*len(initial_point)):
    plt.xlim((-5, 5))
    plt.ylim((-5, 5))
    plt.plot(xx_list[i],yy_list[i])
    #point_ani, = plt.plot(xx_list[i][0], yy_list[i][0], "ro")
    point_ani, = plt.plot(xx_list[i][0], yy_list[i][0], "r")
    point_ani_list.append(point_ani)
    plt.grid(ls="--")

plt.plot([initial_point[0][0],initial_point[1][0],initial_point[2][0],initial_point[3][0],initial_point[4][0],initial_point[5][0]],[initial_point[0][1],initial_point[1][1],initial_point[2][1],initial_point[3][1],initial_point[4][1],initial_point[5][1]],'o', markersize=4,markeredgecolor='r', markerfacecolor='r') 

print(position_array_list[0].shape[0])
ani = animation.FuncAnimation(fig=fig, func=update, frames=np.arange(0,position_array_list[0].shape[0]),
                              interval=10, blit=True)
plt.show()


