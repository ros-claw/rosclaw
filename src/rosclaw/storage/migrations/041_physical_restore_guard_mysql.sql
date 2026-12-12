-- backend: mysql
CREATE TABLE IF NOT EXISTS physical_restore_guard (
    id INT PRIMARY KEY
);
INSERT IGNORE INTO physical_restore_guard (id) VALUES (1);
