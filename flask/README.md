# CKD Prediction Flask Application

筌띾슣苑� 占쎈뻿占쎌삢 筌욌뜇�넎(CKD) 占쎌굙筌β돦�뱽 占쎌맄占쎈립 占쎌럲 占쎈막占쎈탣�뵳�딉옙占쏙옙�뵠占쎈�∽옙�뿯占쎈빍占쎈뼄. XGBoost 疫꿸퀡而� �솒紐꾨뻿占쎌쑎占쎈뻼 筌뤴뫀�쑞占쎌뱽 占쎄텢占쎌뒠占쎈릭占쎈연 占쎌겫占쎈펶占쎈꺖 占쎈쑓占쎌뵠占쎄숲占쏙옙占� 占쎈뼄占쎈퓮占쎈뼄 野껓옙占쎄텢 占쎈쑓占쎌뵠占쎄숲�몴占� 占쎈꽰占쎈퉸 CKD 獄쏆뮆��� 占쎌맄占쎈퓮占쎈즲�몴占� 占쎌굙筌β돧鍮�占쎈빍占쎈뼄.

## 雅뚯눘�뒄 疫꿸퀡�뮟

- **Nutrition Model**: 占쎌겫占쎈펶占쎈꺖 占쎄퐷�뿆�뫀�쎗 疫꿸퀡而� CKD 占쎌굙筌ο옙
- **Lab Model**: 占쎈뼄占쎈퓮占쎈뼄 野껓옙占쎄텢 野껉퀗�궢 疫꿸퀡而� CKD 占쎌굙筌ο옙
- **SHAP �겫袁⑷퐤**: 占쎌굙筌ο옙 野껉퀗�궢占쎈퓠 占쏙옙占쏙옙釉� 占쎄퐬筌륅옙 揶쏉옙占쎈뮟占쎈립 AI (XAI)
- **占쎈염占쎌죯占쏙옙占썼퉪占� 獄쏄퉭�뀋占쎌맄占쎈땾**: 占쎈짗占쎌뵬 占쎈염占쎌죯占쏙옙占� �뜮袁㏉꺍�몴占� 占쎈꽰占쎈립 占쎌맄占쎈퓮占쎈즲 占쎈즸揶쏉옙
- **占쎈뼄占쎈뻻揶쏉옙 占쎌굙筌ο옙**: 占쎌럲 占쎌뵥占쎄숲占쎈읂占쎌뵠占쎈뮞�몴占� 占쎈꽰占쎈립 筌앸맩�뻻 占쎌굙筌ο옙

## 疫꿸퀣�떊 占쎈뮞占쎄문

- **Backend**: Flask 2.3.2, Gunicorn 21.2.0
- **ML Models**: XGBoost 3.0.5, LightGBM 4.6.0
- **Explainable AI**: SHAP 0.48.0
- **Data Processing**: Pandas 2.3.2, NumPy
- **Deployment**: Docker, Docker Compose

## �뜮醫듼뀲 占쎈뻻占쎌삂

### Docker Compose 占쎄텢占쎌뒠 (亦낅슣�삢)

```bash
# 1. 占쏙옙占쏙옙�삢占쎈꺖 占쎄깻嚥∽옙 占쎌굢占쎈뮉 占쎈꺖占쎈뮞 占쎈뼄占쎌뒲嚥≪뮆諭�
cd /path/to/ckd-flask-app

# 2. Docker Compose嚥∽옙 占쎈뼄占쎈뻬
docker-compose -f docker-compose-public.yml up -d

# 3. �뇡�슢�뵬占쎌뒭占쏙옙占쏙옙肉됵옙苑� 占쎌젔占쎈꺗
# http://localhost:8089
```

### Docker 筌욊낯�젔 占쎄텢占쎌뒠

```bash
# 1. 占쎌뵠沃섎챷占쏙옙 �뜮�슢諭�
docker build -t ckd-flask-app .

# 2. ��뚢뫂��믭옙�뵠占쎄섐 占쎈뼄占쎈뻬
docker run -d -p 8089:8089 --name ckd-flask-app ckd-flask-app

# 3. 嚥≪뮄�젃 占쎌넇占쎌뵥
docker logs -f ckd-flask-app
```

## 占쎄텢占쎌읈 占쎌뒄�뤃�딄텢占쎈퉮

- Docker 20.10 占쎌뵠占쎄맒
- Docker Compose 1.29 占쎌뵠占쎄맒
- 筌ㅼ뮇�꺖 4GB RAM
- 筌ㅼ뮇�꺖 5GB 占쎈탵占쎈뮞占쎄쾿 ��⑤벀而�

## 占쎈늄嚥≪뮇�젰占쎈뱜 �뤃�듼��

```
flask/
占쎈턀占쏙옙占쏙옙占쏙옙 app.py                          # 筌롫뗄�뵥 Flask 占쎈막占쎈탣�뵳�딉옙占쏙옙�뵠占쎈��
占쎈턀占쏙옙占쏙옙占쏙옙 requirements.txt                # Python 占쎌벥鈺곕똻苑�
占쎈턀占쏙옙占쏙옙占쏙옙 Dockerfile                      # Docker 占쎌뵠沃섎챷占쏙옙 �뜮�슢諭� 占쎄퐬占쎌젟
占쎈턀占쏙옙占쏙옙占쏙옙 docker-compose.yml              # Docker Compose 占쎄퐬占쎌젟
占쎈턀占쏙옙占쏙옙占쏙옙 .dockerignore                   # Docker �뜮�슢諭� 占쎌젫占쎌뇚 占쎈솁占쎌뵬
占쎈뉵
占쎈턀占쏙옙占쏙옙占쏙옙 utils/                          # 占쎌��占쎈뼢�뵳�뗫뼒 筌뤴뫀諭�
占쎈뉵   占쎈턀占쏙옙占쏙옙占쏙옙 __init__.py
占쎈뉵   占쎈탵占쏙옙占쏙옙占쏙옙 model_utils.py             # 占쎌뿯占쎌젾 野껓옙筌앾옙 占쎈맙占쎈땾
占쎈뉵
占쎈턀占쏙옙占쏙옙占쏙옙 templates/                      # HTML 占쎈�ο옙逾녺뵳占�
占쎈뉵   占쎈턀占쏙옙占쏙옙占쏙옙 index.html                 # 筌롫뗄�뵥 占쎈읂占쎌뵠筌욑옙
占쎈뉵   占쎈턀占쏙옙占쏙옙占쏙옙 nutrition_model.html       # Nutrition 筌뤴뫀�쑞 占쎈읂占쎌뵠筌욑옙
占쎈뉵   占쎈탵占쏙옙占쏙옙占쏙옙 lab_model.html             # Lab 筌뤴뫀�쑞 占쎈읂占쎌뵠筌욑옙
占쎈뉵
占쎈턀占쏙옙占쏙옙占쏙옙 static/                         # 占쎌젟占쎌읅 占쎈솁占쎌뵬
占쎈뉵   占쎈탵占쏙옙占쏙옙占쏙옙 images/
占쎈뉵
占쎈턀占쏙옙占쏙옙占쏙옙 artifacts/                      # Nutrition 筌뤴뫀�쑞 占쎈솁占쎌뵬
占쎈뉵   占쎈턀占쏙옙占쏙옙占쏙옙 xgb_model.json             # XGBoost 筌뤴뫀�쑞
占쎈뉵   占쎈턀占쏙옙占쏙옙占쏙옙 feature_schema.json        # 占쎈돗筌ｏ옙 占쎈뮞占쎄텕筌랃옙
占쎈뉵   占쎈턀占쏙옙占쏙옙占쏙옙 shap_background.parquet    # SHAP 獄쏄퀗瑗� 占쎈쑓占쎌뵠占쎄숲
占쎈뉵   占쎈턀占쏙옙占쏙옙占쏙옙 CKD_SMART_quartile_file.json
占쎈뉵   占쎈탵占쏙옙占쏙옙占쏙옙 train_scores_*.npy         # 占쎈염占쎌죯占쏙옙占썼퉪占� 占쎌뜒占쎌졃 占쎈뮞�굜遺용선
占쎈뉵
占쎈탵占쏙옙占쏙옙占쏙옙 artifacts_lab/                  # Lab 筌뤴뫀�쑞 占쎈솁占쎌뵬
    占쎈턀占쏙옙占쏙옙占쏙옙 xgb_model_lab.json
    占쎈턀占쏙옙占쏙옙占쏙옙 feature_schema_lab.json
    占쎈턀占쏙옙占쏙옙占쏙옙 shap_background_lab.parquet
    占쎈턀占쏙옙占쏙옙占쏙옙 feature_percentiles_by_age.json
    占쎈탵占쏙옙占쏙옙占쏙옙 train_scores_lab_*.npy
```

## API 占쎈퓦占쎈굡占쎈７占쎌뵥占쎈뱜

### Health Check
```bash
GET /health
```

**占쎌벓占쎈뼗:**
```json
{
  "status": "healthy",
  "nutrition_model": true,
  "lab_model": true,
  "version": "3.0.0 - In-Memory Models"
}
```

### Nutrition Model Prediction
```bash
POST /predict/nutrition
Content-Type: application/json
```

**占쎌뒄筌ｏ옙 占쎌굙占쎈뻻:**
```json
{
  "Gender": 1,
  "Age": 45,
  "Household Income (5th Decile)": 3,
  "Education Level": 2,
  "Energy": 2000,
  "Protein": 70,
  "Fat": 50,
  "Carbohydrate": 300,
  ...
}
```

**占쎌벓占쎈뼗 占쎌굙占쎈뻻:**
```json
{
  "success": true,
  "prediction": {
    "ckd_probability": 0.35,
    "non_ckd_probability": 0.65,
    "prediction_label": 0,
    "threshold": 0.5,
    "top_percent_train": 45.2,
    "decile_train_high_risk": 5,
    "top_percent_age_group": 38.7,
    "age_group": "their forties"
  },
  "shap_explanation": "...",
  "images": {
    "shap_bar": "/outputs/nutrition/shap_instance_bar.png",
    "correlation_heatmap": "/outputs/nutrition/top10_corr_heatmap.png"
  }
}
```

### Lab Model Prediction
```bash
POST /predict/lab
Content-Type: application/json
```

�뜮袁⑸뱛占쎈립 占쎌굨占쎈뻼占쎌몵嚥∽옙 占쎈뼄占쎈퓮占쎈뼄 野껓옙占쎄텢 占쎈쑓占쎌뵠占쎄숲�몴占� 占쎌뿯占쎌젾占쎈릭��⑨옙 野껉퀗�궢�몴占� 獄쏆룇�뮸占쎈빍占쎈뼄.

## 筌뤴뫀�쑞 占쎌젟癰귨옙

### Nutrition Model
- **占쎌뿯占쎌젾 占쎈돗筌ｏ옙**: 25揶쏉옙 (占쎌뵥�뤃�뗫꽰��⑨옙, 占쎌겫占쎈펶占쎈꺖 占쎄퐷�뿆�뫀�쎗, 椰꾨떯而� 占쎄맒占쎄묶)
- **筌뤴뫀�쑞 占쏙옙占쏙옙�뿯**: XGBoost Binary Classifier
- **�빊�뮆�젾**: CKD 獄쏆뮆��� 占쎌넇�몴占� (0-1)

### Lab Model
- **占쎌뿯占쎌젾 占쎈돗筌ｏ옙**: 占쎈뼄占쎈퓮占쎈뼄 野껓옙占쎄텢 野껉퀗�궢
- **筌뤴뫀�쑞 占쏙옙占쏙옙�뿯**: XGBoost Binary Classifier
- **�빊遺쏙옙占� 疫꿸퀡�뮟**: 占쎈염占쎌죯占쏙옙占썼퉪占� 占쎈돗筌ｏ옙 獄쏄퉭�뀋占쎌맄占쎈땾 占쎌젫��⑨옙

## 獄쏄퀬猷� 揶쏉옙占쎌뵠占쎈굡

占쎄맒占쎄쉭占쎈립 獄쏄퀬猷� 揶쏉옙占쎌뵠占쎈굡占쎈뮉 占쎈뼄占쎌벉 �눧紐꾧퐣�몴占� 筌〓챷��쒙옙釉�占쎄쉭占쎌뒄:
- [DEPLOYMENT.md](DEPLOYMENT.md) - 占쎄퐣甕곤옙 獄쏄퀬猷� 揶쏉옙占쎌뵠占쎈굡
- [DISTRIBUTION_GUIDE.md](DISTRIBUTION_GUIDE.md) - 占쏙옙占쏙옙�뵥占쎈퓠野껓옙 獄쏄퀬猷뤄옙釉�占쎈뮉 獄쎻뫖苡�
- [INSTALL.md](INSTALL.md) - 占쎄텢占쎌뒠占쎌쁽 占쎄퐬燁삼옙 揶쏉옙占쎌뵠占쎈굡

## �눧紐꾩젫 占쎈퉸野껓옙

### 占쎈７占쎈뱜 �빊�뫖猷�
```bash
# 占쎄텢占쎌뒠 餓λ쵐�뵥 占쎈늄嚥≪뮇苑�占쎈뮞 占쎌넇占쎌뵥
lsof -i :8089

# 占쎈뼄�몴占� 占쎈７占쎈뱜嚥∽옙 占쎈뼄占쎈뻬
docker run -d -p 9090:8089 --name ckd-flask-app ckd-flask-app
```

### Permission 占쎈퓠占쎌쑎
```bash
# outputs 占쎈쨨占쎈쐭 亦낅슦釉� 占쎈땾占쎌젟
chmod 777 outputs outputs_lab logs
```

### 嚥≪뮄�젃 占쎌넇占쎌뵥
```bash
# 占쎈뼄占쎈뻻揶쏉옙 嚥≪뮄�젃
docker logs -f ckd-flask-app

# 筌ㅼ뮄�젏 100餓ο옙
docker logs --tail 100 ckd-flask-app
```

## 揶쏆뮆而� 占쎌넎野껓옙 占쎄퐬占쎌젟

Docker 占쎈씨占쎌뵠 嚥≪뮇類꾬옙肉됵옙苑� 揶쏆뮆而삼옙釉�占쎈뮉 野껋럩�뒭:

```bash
# 1. 揶쏉옙占쎄맒占쎌넎野껓옙 占쎄문占쎄쉐
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. 占쎌벥鈺곕똻苑� 占쎄퐬燁삼옙
pip install -r requirements.txt

# 3. 揶쏆뮆而� 筌뤴뫀諭뜻에占� 占쎈뼄占쎈뻬
export FLASK_DEBUG=true
python app.py
```

## 占쎄쉐占쎈뮟

- **筌뤴뫀�쑞 嚥≪뮆逾�**: 占쎈뻻占쎌삂 占쎈뻻 占쎈립 甕곕뜄彛� 筌롫뗀�걟�뵳�딅퓠 嚥≪뮆諭�
- **占쎈짗占쎈뻻 占쎌뒄筌ｏ옙**: Gunicorn 4 workers嚥∽옙 癰귣쵎�졊 筌ｌ꼶�봺
- **占쎌벓占쎈뼗 占쎈뻻揶쏉옙**: 占쎈즸域뱄옙 < 1�룯占� (SHAP ��④쑴沅� 占쎈７占쎈맙)

## 癰귣똻釉�

- 占쎌맅 Non-root 占쎄텢占쎌뒠占쎌쁽嚥∽옙 ��뚢뫂��믭옙�뵠占쎄섐 占쎈뼄占쎈뻬 (UID: 1015)
- 占쎌맅 筌ㅼ뮇�꺖 亦낅슦釉� 占쎌뜚燁삼옙
- 占쎌맅 Health check�몴占� 占쎈꽰占쎈립 ��뚢뫂��믭옙�뵠占쎄섐 占쎄맒占쎄묶 筌뤴뫀�빍占쎄숲筌랃옙
- 占쎌뒔�닼占� HTTPS占쎈뮉 �뵳�됱쒔占쎈뮞 占쎈늄嚥≪빘�뻻(nginx 占쎈쾻)�몴占� 占쎈꽰占쎈퉸 占쎄퐬占쎌젟 亦낅슣�삢

## 占쎌뵬占쎌뵠占쎄퐨占쎈뮞

占쎌뵠 占쎈늄嚥≪뮇�젰占쎈뱜占쎈뮉 占쎈염�뤃占� 獄쏉옙 �뤃癒��몓 筌뤴뫗�읅占쎌몵嚥∽옙 占쎄텢占쎌뒠占쎈쭢占쎈빍占쎈뼄.

## 甕곌쑴�읈 占쎌뿳占쎈뮞占쎈꽅�뵳占�

- **v3.0.0** (2025-12-07)
  - In-Memory 筌뤴뫀�쑞 嚥≪뮆逾ワ옙�몵嚥∽옙 占쎄쉐占쎈뮟 揶쏆뮇苑�
  - Docker 疫꿸퀡而� 獄쏄퀬猷� 筌욑옙占쎌뜚
  - Gunicorn占쎌뱽 占쎈꽰占쎈립 占쎈늄嚥≪뮆�쐮占쎈�� 獄쏄퀬猷�
  - 占쎈염占쎌죯占쏙옙占썼퉪占� 獄쏄퉭�뀋占쎌맄占쎈땾 疫꿸퀡�뮟 �빊遺쏙옙占�

## �눧紐꾩벥

疫꿸퀣�떊 筌욑옙占쎌뜚占쎌뵠占쎄돌 �눧紐꾩벥 占쎄텢占쎈퉮占쏙옙占� �꽴占썹뵳�딆쁽占쎈퓠野껓옙 占쎈염占쎌뵭占쎈릭占쎄쉭占쎌뒄.

---

**雅뚯눘�벥**: 占쎌뵠 占쎈막占쎈탣�뵳�딉옙占쏙옙�뵠占쎈�∽옙占쏙옙 占쎌벥�뙴占� 筌욊쑬�뼊 占쎈즲�뤃�덌옙占� 占쎈툡占쎈뻸占쎈빍占쎈뼄. 占쎌굙筌ο옙 野껉퀗�궢占쎈뮉 筌〓㈇��э옙�뒠占쎌뵠筌롳옙, 占쎈뼄占쎌젫 占쎌벥�뙴占� 筌욊쑬�뼊占쏙옙占� 占쎌읈�눧紐꾩벥占쏙옙占� 占쎄맒占쎈뼖占쎈릭占쎄쉭占쎌뒄.
