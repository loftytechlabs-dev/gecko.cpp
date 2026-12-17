#pragma once

#include "gecko/core.hpp"

#include <string>
#include <vector>

namespace gecko::sql {

enum class SqlDialect {
  PostgreSQL = 0,
  MySQL = 1,
  SQLite = 2,
  MSSQL = 3,
  DuckDB = 4,
};

enum class SqlStatementKind {
  Select = 0,
  Insert = 1,
  Update = 2,
  Delete = 3,
  Ddl = 4,
  Other = 5,
};

struct SchemaColumn {
  std::string name;
  std::string data_type;
  bool is_primary_key = false;
  bool nullable = true;
  std::string references_table;
  std::string references_column;
};

struct SchemaTable {
  std::string name;
  std::vector<SchemaColumn> columns;
};

struct SqlValidationResult {
  bool valid = false;
  SqlStatementKind kind = SqlStatementKind::Other;
  bool multiple_statements = false;
  bool requires_confirmation = false;
  bool missing_where_clause = false;
  std::vector<std::string> referenced_tables;
  std::vector<std::string> issues;
};

[[nodiscard]] const char* dialect_name(SqlDialect d) noexcept;
[[nodiscard]] std::vector<SchemaTable> select_relevant_schema(const std::string& nl_query,
                                                              const std::vector<SchemaTable>& tables,
                                                              size_t max_tables = 6);

[[nodiscard]] std::string build_nl_to_sql_prompt(const std::string& nl_query,
                                                 SqlDialect dialect,
                                                 const std::vector<SchemaTable>& relevant_tables);

[[nodiscard]] std::string build_sql_explain_prompt(const std::string& sql_query, SqlDialect dialect);
[[nodiscard]] std::string build_sql_fix_prompt(const std::string& broken_sql,
                                                 const std::string& db_error,
                                                 SqlDialect dialect,
                                                 const std::vector<SchemaTable>& relevant_tables);
[[nodiscard]] std::string build_sql_optimize_prompt(const std::string& sql_query,
                                                      const std::string& explain_plan,
                                                      SqlDialect dialect);

// Parses & validates SQL against schema & safety rules (strips literals/comments before inspection).
[[nodiscard]] SqlValidationResult validate_sql(const std::string& sql,
                                               const std::vector<SchemaTable>& schema);

}  // namespace gecko::sql
