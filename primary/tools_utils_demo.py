# 创建tools的方式有两种
# 一种是：使用@tools
# 另一种是 在调用的时候指定
from langchain_core.tools import tool  # 注意正确的导入路径

def getWeather():
    """获取天气信息"""
    msg = f"""
        今天天气不错：
        天气：晴
        温度：25度
        风向：北风
        湿度：60%
    """
    return msg
