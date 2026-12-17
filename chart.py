from PIL import Image,ImageDraw,ImageFont
import csv,os
im=Image.new('RGB',(1200,1500),'#F6F5EF');d=ImageDraw.Draw(im)
navy='#102b40';teal='#006e60';red='#a23d2b';grey='#435c6b';mint='#94edd4'
def t(x,y,s,n,c=navy,a='lm',bold=True):
 path='/usr/share/fonts/truetype/artifacts/inter/Inter_'+('700Bold' if bold else '400Regular')+'.ttf'
 f=ImageFont.truetype(path if os.path.exists(path) else ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'),n)
 while d.textbbox((x,y),s,font=f,anchor=a)[2]>1146 or d.textbbox((x,y),s,font=f,anchor=a)[0]<54:f=f.font_variant(size=f.size-1)
 d.text((x,y),s,font=f,fill=c,anchor=a)
d.rectangle((0,0,1200,375),navy)
t(60,60,'PEOPLE ANALYTICS    /    MODEL EVALUATION',28,mint)
t(58,168,'84% accurate.',103,'white')
t(58,286,'Every departure missed.',84,'white')
t(62,440,'A rule that always predicts “stay” gets 1,233 of 1,470',39)
t(62,493,'records right. It misses all 237 departures.',39)
t(62,600,'Departures detected',49)
rows=[x for x in csv.DictReader(open('metrics.csv')) if float(x['Threshold'])==.3 and x['Model']!='Random forest']
for i,r in enumerate(rows):
 y=696+180*i
 t(62,y,r['Model'],38)
 t(1138,y,r['TP']+' of 237',40,teal if i else red,'rm')
 d.rounded_rectangle((62,y+40,1138,y+80),12,'#d6dedd')
 if i:d.rounded_rectangle((62,y+40,62+1076*int(r['TP'])/237,y+80),12,teal)
 t(62,y+118,f"{float(r['Accuracy']):.1%} accuracy    /    {r['FP']} false alarms",31,grey,bold=False)
d.rounded_rectangle((60,1072,1140,1300),20,navy)
t(90,1133,'Almost identical accuracy. Different errors.',43,mint)
t(90,1203,'At a 0.30 threshold, logistic regression caught 128',36,'white',bold=False)
t(90,1256,'departures but also flagged 129 people who stayed.',36,'white',bold=False)
t(62,1366,'Source: IBM fictional HR dataset  •  Five-fold cross-validation',29,grey)
t(62,1422,'Both accuracy scores round to 84%. Departure reasons are unknown.',29,grey,bold=False)
im.save('Attrition.png')
