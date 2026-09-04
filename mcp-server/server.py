import mysql.connector
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("SQL MCP Server")

def get_db_connection():
    return mysql.connector.connect(
        host="mysql",
        user="mcpuser",
        password="mcp123",
        port=3306,
        database="sql_docker_lab"
    )

@mcp.tool()
def get_department_data():
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    cursor.execute("SELECT * FROM Department")
    result = cursor.fetchall()

    cursor.close()
    connection.close()

    return result

if __name__ == "__main__":
    mcp.run()
