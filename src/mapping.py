"""Country-vector backdrop: no raster tile server or API key needed."""
import json, urllib.request
from pathlib import Path
import folium

URL='https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson'

def create_map(location=(55,40),zoom_start=3):
    asset=Path('assets/naturalearth_countries.geojson');asset.parent.mkdir(exist_ok=True)
    if not asset.exists():
        with urllib.request.urlopen(URL,timeout=60) as response:
            raw=json.load(response)
        # Keep geometry and a single display property; embed data in each map.
        for feature in raw['features']:
            feature['properties']={'name':feature['properties'].get('ADMIN','')}
        asset.write_text(json.dumps(raw,ensure_ascii=False))
    m=folium.Map(location=location,zoom_start=zoom_start,tiles=None,control_scale=True,prefer_canvas=True,height=600)
    folium.GeoJson(json.loads(asset.read_text()),name='Страны (Natural Earth)',control=False,style_function=lambda f:dict(color='#94a3b8',weight=.7,fillColor='#edf2f7',fillOpacity=1),tooltip=folium.GeoJsonTooltip(fields=['name'],aliases=['Страна:'])).add_to(m)
    for name,lat,lon in [('Москва',55.75,37.62),('Санкт-Петербург',59.94,30.31),('Казань',55.79,49.12),('Сочи',43.60,39.73),('Калининград',54.71,20.51),('Екатеринбург',56.84,60.61),('Новосибирск',55.03,82.92)]:
        folium.CircleMarker([lat,lon],radius=2,color='#475569',tooltip=name,fill=True).add_to(m)
    m.get_root().html.add_child(folium.Element('<div style="position:fixed;bottom:6px;left:8px;z-index:999;background:white;padding:4px;font:12px sans-serif">Подложка: Natural Earth · границы обобщены · внешние тайлы не используются</div>'))
    return m


def render_gallery(output='outputs/colab'):
    from datetime import datetime
    out=Path(output);samples=json.loads((out/'production/gallery.json').read_text())
    m=create_map();bounds=[]
    for category,color in [('correct','#0072B2'),('incorrect','#D55E00')]:
        for index,track in enumerate(samples.get(category,[])):
            visible=index==0
            layer=folium.FeatureGroup(name=f"{category}: {track['id']} ({track['source']})",show=visible)
            rr=track['rows'];coords=[[r['latitude'],r['longitude']] for r in rr]
            if visible:bounds.extend(coords)
            for i in range(1,len(rr)):
                dt=(datetime.fromisoformat(rr[i]['time'])-datetime.fromisoformat(rr[i-1]['time'])).total_seconds()
                if dt<=300:folium.PolyLine(coords[i-1:i+1],color=color,weight=3).add_to(layer)
            for i in track['points']:folium.CircleMarker(coords[i],radius=4,color='black',tooltip=f"Точка {i}: {rr[i]['time']}").add_to(layer)
            layer.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    if bounds:m.fit_bounds(bounds)
    m.save(str(out/'production/map.html'))
    return m
